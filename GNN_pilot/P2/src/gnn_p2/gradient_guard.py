"""Audited optional single-sync finite-gradient guard for the P2 trainer.

The on-disk trainer is not edited. Exactly its encoder-gradient For statement
is replaced in a copied AST. Base source and generated function hashes remain
separate. No loss, gradient, optimizer, sampler or RNG operation is replaced.
"""
from __future__ import annotations
import ast
import copy
import hashlib
import inspect
from pathlib import Path
import textwrap
import torch


def encoder_gradients_finite(encoder):
    gradients=[parameter.grad for parameter in encoder.parameters() if parameter.grad is not None]
    if not gradients:
        return True
    # The benchmark uses dense same-device float32 parameter gradients. Retain
    # original behavior for other tensor layouts/devices/dtypes, rather than
    # silently changing safety-check semantics by cross-device/promotion rules.
    if (any(g.layout!=torch.strided for g in gradients) or
        len({g.device for g in gradients})!=1 or len({g.dtype for g in gradients})!=1):
        return all(bool(torch.isfinite(g).all()) for g in gradients)
    return torch.isfinite(torch.cat([g.reshape(-1) for g in gradients])).all()


def build_single_sync_train(generated_source_path=None):
    from . import training
    if generated_source_path is not None:
        destination=Path(generated_source_path).resolve()
        original_source=Path(training.__file__).resolve()
        if destination==original_source or (destination.exists() and destination.samefile(original_source)):
            raise ValueError('Generated function output must not overwrite the original trainer source.')
    base=training.train
    source=textwrap.dedent(inspect.getsource(base))
    tree=ast.parse(source)
    pattern=ast.parse('''for p in encoder.parameters():
    if p.grad is not None and not torch.isfinite(p.grad).all():
        raise FloatingPointError(f"Nonfinite gradient at {step+1}")
''').body[0]
    signature=ast.dump(pattern,include_attributes=False)
    matches=[node for node in ast.walk(tree) if isinstance(node,ast.For)
             and ast.dump(node,include_attributes=False)==signature]
    if len(matches)!=1:
        raise RuntimeError(f"Expected exactly one original finite-gradient For guard; found {len(matches)}")
    replacement=ast.If(test=ast.UnaryOp(op=ast.Not(),operand=ast.Call(
        func=ast.Name(id='_gnn_single_sync_gradients_finite',ctx=ast.Load()),
        args=[ast.Name(id='encoder',ctx=ast.Load())],keywords=[])),
        body=copy.deepcopy(pattern.body[0].body),orelse=[])
    marker_signature=ast.dump(replacement,include_attributes=False)

    class Replace(ast.NodeTransformer):
        def visit_For(self,node):
            if ast.dump(node,include_attributes=False)==signature:
                return ast.copy_location(copy.deepcopy(replacement),node)
            return self.generic_visit(node)

    generated=Replace().visit(copy.deepcopy(tree))
    ast.fix_missing_locations(generated)

    class Normalize(ast.NodeTransformer):
        def visit_For(self,node):
            if ast.dump(node,include_attributes=False)==signature:return ast.Pass()
            return self.generic_visit(node)
        def visit_If(self,node):
            if ast.dump(node,include_attributes=False)==marker_signature:return ast.Pass()
            return self.generic_visit(node)

    unchanged=(ast.dump(Normalize().visit(copy.deepcopy(tree)),include_attributes=False)==
               ast.dump(Normalize().visit(copy.deepcopy(generated)),include_attributes=False))
    if not unchanged:raise AssertionError("Unexpected AST change outside the one safety guard")
    generated_source=ast.unparse(generated)+'\n'
    filename='<gnn_p2.train.single_sync_finite.v1>'
    if generated_source_path is not None:
        destination=Path(generated_source_path);destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(generated_source);filename=str(destination)
    namespace=dict(training.__dict__)
    namespace['_gnn_single_sync_gradients_finite']=encoder_gradients_finite
    exec(compile(generated_source,filename,'exec'),namespace)
    metadata={
        'backend':'single_sync_encoder_finite_guard_ast_v1',
        'base_module_source':str(Path(training.__file__).resolve()),
        'base_module_sha256':hashlib.sha256(Path(training.__file__).read_bytes()).hexdigest(),
        'base_function_sha256':hashlib.sha256(source.encode()).hexdigest(),
        'generated_function_sha256':hashlib.sha256(generated_source.encode()).hexdigest(),
        'helper_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'matched_original_for_statements':len(matches),
        'outside_guard_ast_identical':unchanged,
        'protocol':'Replace exactly encoder.parameters finite-gradient For with equivalent dense same-device concatenation and one isfinite.all host check; preserve original raise; fallback to original checks for mixed layout/device/dtype.',
        'original_hashes_preserved':True,
    }
    return namespace['train'],metadata
