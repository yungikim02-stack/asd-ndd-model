import numpy as np
import pandas as pd
import pytest
import hashlib
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

import validate_full_master_representation as validation


def test_permutations_are_unique_donor_units_and_preserve_class_counts():
    identifiers=["person_a","person_b","person_c","person_d","person_e"]
    labels=np.array([1,1,0,0,0])
    first=validation.permutation_memberships(identifiers,labels,permutations=49,seed=17)
    second=validation.permutation_memberships(identifiers,labels,permutations=49,seed=17)
    assert np.array_equal(first,second)
    assert np.array_equal(first[0],labels)
    assert np.all(first.sum(1)==2)
    assert set(np.unique(first))=={0,1}
    with pytest.raises(ValueError,match="unique donor"):
        validation.permutation_memberships(["same","same","other"],[1,1,0],permutations=5,seed=17)


def test_BH_and_separate_declared_families_keep_skips_out_of_denominator():
    result=validation.bh_fdr([.01,.04,.03,.002,np.nan])
    assert np.allclose(result[:4],[.02,.04,.04,.008])
    assert np.isnan(result[4])
    frame=pd.DataFrame({"representation":["E1","E1","E2","E2"],"p_value":[.01,.1,.04,np.nan]})
    corrected=validation.apply_families(frame,["representation"])
    assert np.allclose(corrected.q_value[:3],[.02,.1,.04])
    assert corrected.family_size.to_list()==[2,2,1,1]


def test_cross_donor_knn_excludes_all_rows_for_same_actual_identifier():
    reference=np.array([[1.,0.],[.999,.001],[0.,1.],[-1.,0.],[0.,0.]])
    # Two different cells/libraries with the same donor are both excluded.
    neighbors,counts=validation.cross_donor_knn(reference,[[1.,0.]],
        ["same","same","different_b","different_c","different_zero"],["same"],k_values=(1,2,3))
    assert counts.tolist()==[2]
    assert neighbors[0].tolist()==[2,3,-1]
    assert not ({0,1}&set(neighbors[0]))


def test_distance_and_Wasserstein_permutations_match_direct_donor_calculation():
    values=np.array([[0.,.1],[.2,0.],[.1,.2],[1.,1.],[1.2,.8],[.9,1.3]])
    labels=np.array([0,0,0,1,1,1])
    membership=validation.permutation_memberships(list("abcdef"),labels,permutations=9,seed=11)
    directions=np.array([[1.,0.],[0.,1.],[1/np.sqrt(2),1/np.sqrt(2)]])
    result=validation.distance_statistics(values,membership,bandwidth2=.7,directions=directions,batch_size=3)
    for index,assignment in enumerate(membership):
        a=values[assignment.astype(bool)];b=values[~assignment.astype(bool)]
        energy=2*cdist(a,b).mean()-cdist(a,a).mean()-cdist(b,b).mean()
        mmd=(np.exp(-cdist(a,a)**2/(2*.7)).mean()+np.exp(-cdist(b,b)**2/(2*.7)).mean()
             -2*np.exp(-cdist(a,b)**2/(2*.7)).mean())
        sliced=np.mean([wasserstein_distance(a@direction,b@direction) for direction in directions])
        assert result["energy_distance"][index]==pytest.approx(energy,abs=1e-12)
        assert result["rbf_mmd2"][index]==pytest.approx(mmd,abs=1e-12)
        assert result["sliced_wasserstein1"][index]==pytest.approx(sliced,abs=1e-12)
    assert validation.permutation_pvalue([1.,0.,1.,2.])==.75


def test_scaler_uses_only_train_and_balances_donors_contexts_not_sources():
    groups=pd.DataFrame({"donor_id":["a","a","a","b","heldout"],
        "broad_cell_type":["Exc","Exc","Ast","Exc","Exc"],"coarse_region":["C"]*5,
        "model_split":["train"]*4+["test"],"cells":[8,2,2,4,100]})
    values=np.array([[1.],[3.],[5.],[7.],[1000.]])
    sums=values*groups.cells.to_numpy()[:,None];squares=values**2*groups.cells.to_numpy()[:,None]
    mean,std,report=validation.fit_group_balanced_scaler(groups,sums,squares)
    # donor a: mean of contexts (1.4 and 5)=3.2; donor b:7; equal donors =>5.1
    assert mean[0]==pytest.approx(5.1)
    altered=sums.copy();altered[-1]=1e12
    changed_std=squares.copy();changed_std[-1]=1e30
    alternate=validation.fit_group_balanced_scaler(groups,altered,changed_std)
    assert np.array_equal(alternate[0],mean) and np.array_equal(alternate[1],std)
    assert report["donors"]==2 and report["contexts"]==3 and report["test_or_validation_used"] is False


def test_fixed_train_axis_projection_uses_whole_heldout_donor_permutations():
    values=np.array([[-1.,0.],[-.8,.2],[-.7,-.1],[1.,0.],[.8,.2],[.7,-.1]])
    labels=np.array([0,0,0,1,1,1]);axis=np.array([2.,0.])
    membership=validation.permutation_memberships(list("abcdef"),labels,permutations=19,seed=14)
    facts,projections=validation._fixed_projection_test(values,labels,membership,axis)
    assert np.array_equal(projections,values[:,0])
    assert facts["projection_difference"]==pytest.approx(values[3:,0].mean()-values[:3,0].mean())
    assert facts["direction_cosine"]==pytest.approx(1.)
    assert np.array_equal(axis,[2.,0.])


def test_reference_balancing_selects_sources_then_distinct_donors():
    rows=[]
    for source in ("s1","s2"):
        for donor in range(3):
            for cell in range(3):rows.append({"dataset":source,"broad_cell_type":"Exc","donor_id":f"{source}_{donor}",
                                             "priority":donor*3+cell,"master_row":len(rows)})
    panel=validation.balanced_panel(pd.DataFrame(rows),6)
    assert panel.dataset.value_counts().to_dict()=={"s1":3,"s2":3}
    assert panel.donor_id.nunique()==6


def test_chunked_aggregation_matches_all_cell_means_and_preserves_inputs(tmp_path):
    prepared=tmp_path/"results/prepared_20261126";prepared.mkdir(parents=True)
    e2_folder=tmp_path/"results/disease_20261126/seed_20261126";e2_folder.mkdir(parents=True)
    output=tmp_path/"new_validation";output.mkdir()
    records=[]
    for donor in range(4):
        for cell in range(3):
            records.append({"dataset":"source","donor_id":f"d{donor}","class_label":"Control" if donor%2==0 else "Case",
                "broad_cell_type":"Exc","coarse_region":"Cortex","model_split":"train" if donor<3 else "test",
                "master_row":len(records),"cell_id":f"d{donor}:{cell}","library_id":f"library{donor}","supervised_eligible":True})
    metadata=pd.DataFrame(records);metadata.to_csv(prepared/"metadata.tsv.gz",sep="\t",index=False)
    rng=np.random.default_rng(7);first=rng.normal(size=(12,128)).astype(np.float32);second=rng.normal(size=(12,128)).astype(np.float32)
    np.save(prepared/"readouts.npy",first);np.save(e2_folder/"cell_embeddings.npy",second)
    np.save(prepared/"train_mean.npy",np.zeros(128));np.save(prepared/"train_std.npy",np.ones(128))
    validation.write_json(prepared/"preparation_manifest.json",{"cell_order_sha256":hashlib.sha256("\n".join(metadata.cell_id).encode()).hexdigest()})
    design={"cells":12,"neighbor_panel":{"reservoir_cells_per_source_type_donor":3,"max_reference_cells":12,"max_query_cells":4}}
    validation.write_json(output/"design.json",design)
    old=(prepared/"readouts.npy").read_bytes()
    manifest=validation.aggregate(tmp_path,output,design,lambda *a,**k:None,chunk_rows=5)
    groups=pd.read_csv(output/"donor_context_groups.tsv.gz",sep="\t")
    arrays=np.load(output/"donor_context_embeddings.npz")
    for index,row in groups.iterrows():
        positions=metadata.donor_id.eq(row.donor_id).to_numpy()
        assert np.allclose(arrays["E1_native"][index],first[positions].mean(0),atol=1e-7)
        assert np.allclose(arrays["E2_native"][index],second[positions].mean(0),atol=1e-7)
    assert manifest["cells_streamed"]==12 and manifest["full_cell_order_sha256_verified"]
    assert manifest["E2_train_scaler"]["donors"]==3 and manifest["query_cells"]==4
    assert (prepared/"readouts.npy").read_bytes()==old
