#!/usr/bin/env Rscript
# Full-cell Milo DA within context; no equal-cell downsampling for DA counts.
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 1) stop("Usage: 23_run_milo.R job.json")
suppressPackageStartupMessages({library(miloR); library(SingleCellExperiment)
  library(BiocNeighbors); library(Matrix); library(jsonlite)})
job <- fromJSON(args[1])
set.seed(job$seed)
meta <- read.delim(job$metadata, check.names=FALSE, stringsAsFactors=FALSE)
z <- matrix(readBin(job$embedding, what="numeric", n=job$cells*job$dimension,
                    size=4, endian="little"), ncol=job$dimension, byrow=TRUE)
stopifnot(nrow(z)==nrow(meta), all(is.finite(z)), !anyDuplicated(meta$cell_id))
all_results <- list(); statuses <- list(); count_tables <- list()
for (ctx in sort(unique(meta$context))) {
  use <- which(meta$context == ctx)
  md <- meta[use,,drop=FALSE]; zz <- z[use,,drop=FALSE]
  rownames(md) <- md$cell_id; rownames(zz) <- md$cell_id
  groups <- unique(md$donor_id)
  design <- md[match(groups, md$donor_id),c("donor_id","condition","batch_capture")]
  rownames(design) <- design$donor_id
  design$condition <- factor(design$condition, levels=c("control",job$disease))
  design$batch_capture <- factor(design$batch_capture)
  if (min(table(design$condition)) < job$min_groups) {
    statuses[[length(statuses)+1]] <- data.frame(context=ctx, design="condition",
      status="skipped", reason="Too few independent groups in context")
    next
  }
  # A zero assay is only an SCE container: this analysis uses the supplied latent.
  sce <- SingleCellExperiment(assays=list(counts=Matrix(0,nrow=1,ncol=nrow(md),sparse=TRUE)),
    colData=S4Vectors::DataFrame(md), reducedDims=S4Vectors::SimpleList(EMBED=zz))
  colnames(sce) <- md$cell_id
  message("Milo context ",ctx,": ",nrow(md)," cells; ",nrow(design)," groups")
  milo <- Milo(sce)
  milo <- buildGraph(milo,k=job$k,d=ncol(zz),reduced.dim="EMBED",
                    BNPARAM=AnnoyParam(ntrees=job$ntrees,search.mult=job$search_mult))
  scheme <- if (is.null(job$refinement_scheme)) "graph" else job$refinement_scheme
  milo <- makeNhoods(milo,k=job$k,d=ncol(zz),prop=job$prop,
                     refined=TRUE,reduced_dims="EMBED",refinement_scheme=scheme)
  milo <- countCells(milo,samples="donor_id",meta.data=md)
  # Exact same Euclidean neighborhood matrices as calcNhoodDistance, using
  # compiled stats::dist instead of miloR 2.2's nested R apply for every pair.
  membership <- as(nhoods(milo),"CsparseMatrix")
  nd <- lapply(seq_len(ncol(membership)),function(j) {
    positions <- membership@i[seq.int(membership@p[j]+1,membership@p[j+1])]+1
    matrix <- as.matrix(stats::dist(zz[positions,,drop=FALSE]))
    nn <- length(positions)
    sparseMatrix(i=rep(seq_len(nn),each=nn),j=rep(seq_len(nn),nn),
      x=as.vector(t(matrix)),dimnames=list(rownames(zz)[positions],rownames(zz)[positions]),repr="T")
  })
  names(nd) <- as.character(unlist(nhoodIndex(milo)))
  nhoodDistances(milo) <- nd
  design <- design[colnames(nhoodCounts(milo)),,drop=FALSE]
  sizes <- as.numeric(table(factor(md$donor_id,levels=rownames(design))))
  names(sizes) <- rownames(design)
  nc <- as.matrix(nhoodCounts(milo))
  nt <- data.frame(context=ctx,neighborhood=rownames(nc),nc,check.names=FALSE)
  count_tables[[length(count_tables)+1]] <- nt
  formulas <- list(condition=~condition)
  if (nlevels(design$batch_capture)>1) formulas$batch_condition <- ~batch_capture+condition
  for (name in names(formulas)) {
    form <- formulas[[name]]; mm <- model.matrix(form,design)
    rank <- qr(mm)$rank; residual_df <- nrow(mm)-rank
    if (rank < ncol(mm) || residual_df < 2) {
      statuses[[length(statuses)+1]] <- data.frame(context=ctx,design=name,status="not_estimable",
        reason=paste("design rank",rank,"columns",ncol(mm),"residual_df",residual_df))
      next
    }
    answer <- testNhoods(milo,design=form,design.df=design,robust=TRUE,
       fdr.weighting="k-distance",reduced.dim="EMBED",cell.sizes=sizes)
    if (length(unique(md$cell_type)) == 1) {
      # miloR 2.2 annotateNhoods drops a dimension for a single annotation.
      answer$cell_type <- unique(md$cell_type)
      answer$cell_type_fraction <- 1
    } else {
      answer <- annotateNhoods(milo,answer,coldata_col="cell_type")
    }
    answer$context <- as.character(ctx);answer$design <- name
    answer$residual_df <- residual_df
    all_results[[length(all_results)+1]] <- answer
    statuses[[length(statuses)+1]] <- data.frame(context=ctx,design=name,status="completed",reason="")
  }
}
if (!length(all_results)) stop("No estimable Milo comparison")
write.table(do.call(rbind,all_results),file=file.path(job$output,"milo_neighborhoods.tsv"),
  sep="\t",quote=FALSE,row.names=FALSE)
write.table(do.call(rbind,statuses),file=file.path(job$output,"milo_status.tsv"),
  sep="\t",quote=FALSE,row.names=FALSE)
# Contexts may contain different donor sets; save per-context count tables.
for (j in seq_along(count_tables)) write.table(count_tables[[j]],
  file=file.path(job$output,paste0("milo_counts_",j,".tsv")),sep="\t",quote=FALSE,row.names=FALSE)
writeLines(capture.output(sessionInfo()),file.path(job$output,"milo_session_info.txt"))
write_json(list(status="completed",cells=nrow(meta),dimension=ncol(z),
  miloR=as.character(packageVersion("miloR")),edgeR=as.character(packageVersion("edgeR")),
  graph="Annoy approximate Euclidean neighbors on full native embedding",
  refinement_scheme=scheme,
  distance_backend="stats::dist; identical Euclidean matrices to miloR::calcNhoodDistance",
  original_cell_counts=TRUE,independent_unit=job$independent_unit,
  raw_expression_used=FALSE,seed=job$seed),file.path(job$output,"milo_run.json"),pretty=TRUE,auto_unbox=TRUE)
