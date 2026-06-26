# geneEXPLORE Elastic Net 基线
# 用法: cd DeepMethyGene/data/Cancer_Data/BRCA && Rscript ../../../Model/geneEXPLORE.r BRCA

library(GenomicRanges)
library(glmnet)
library(jsonlite)

args <- commandArgs(trailingOnly = TRUE)
study <- if (length(args) >= 1) args[1] else "BRCA"
library(R.utils)
start_time <- Sys.time()

timestamp_now <- function() {
  format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
}

load_progress <- function(path) {
  if (!file.exists(path) || file.info(path)$size == 0) {
    return(NULL)
  }
  tryCatch(fromJSON(path), error = function(e) NULL)
}

save_progress <- function(path, payload) {
  tmp_path <- paste0(path, ".tmp")
  writeLines(toJSON(payload, pretty = TRUE, auto_unbox = TRUE, null = "null"), tmp_path)
  file.rename(tmp_path, path)
}

read_predictions <- function(path) {
  if (!file.exists(path) || file.info(path)$size == 0) {
    return(data.frame(gene_id = character(), mean_r2 = numeric(), stringsAsFactors = FALSE))
  }
  tryCatch({
    lines <- readLines(path)
    if (length(lines) < 2) {
      return(data.frame(gene_id = character(), mean_r2 = numeric(), stringsAsFactors = FALSE))
    }
    header <- strsplit(lines[1], "\t")[[1]]
    if (!"gene_id" %in% header || !"mean_r2" %in% header) {
      stop("missing required column in header")
    }
    gene_id_idx <- which(header == "gene_id")
    mean_r2_idx <- which(header == "mean_r2")
    data_lines <- lines[-1]
    parsed <- lapply(data_lines, function(line) {
      fields <- strsplit(line, "\t")[[1]]
      if (length(fields) < max(gene_id_idx, mean_r2_idx)) return(NULL)
      r2_val <- suppressWarnings(as.numeric(fields[mean_r2_idx]))
      if (is.na(r2_val)) return(NULL)
      list(gene_id = fields[gene_id_idx], mean_r2 = r2_val)
    })
    bad_count <- sum(vapply(parsed, is.null, logical(1)))
    if (bad_count > 0) {
      cat(sprintf("\n[WARN] Skipped %d corrupted line(s) in %s\n", bad_count, path))
    }
    valid <- parsed[!vapply(parsed, is.null, logical(1))]
    if (length(valid) == 0) {
      return(data.frame(gene_id = character(), mean_r2 = numeric(), stringsAsFactors = FALSE))
    }
    data.frame(
      gene_id = vapply(valid, `[[`, "gene_id", FUN.VALUE = ""),
      mean_r2 = vapply(valid, `[[`, "mean_r2", FUN.VALUE = 0.0),
      stringsAsFactors = FALSE
    )
  }, error = function(e) {
    cat(sprintf("\n[WARN] Failed to read existing predictions: %s\n", conditionMessage(e)))
    data.frame(gene_id = character(), mean_r2 = numeric(), stringsAsFactors = FALSE)
  })
}

safe_round_stat <- function(x, fn) {
  if (length(x) == 0) {
    return(NA_real_)
  }
  round(fn(x), 4)
}

load(paste(study, ".data.Rdata", sep = ""))
load(paste("probe.per.promoter_", study, ".Rdata", sep = ""))

sample.id <- colnames(data$meth)
patient.id <- substr(sample.id, 1, 12)

dup.tf <- duplicated(patient.id) | duplicated(patient.id, fromLast = TRUE)
dup.id <- patient.id[dup.tf]
dup.unique.id <- unique(dup.id)

promoter <- read.delim("../hg19_promoter.txt")
promoter.range <- GRanges(seqnames = promoter$chrID, ranges = IRanges(start=promoter$start, end=promoter$end), strand = promoter$strand, gene.name =promoter$gene.name)

gene.lists <-promoter.range$gene.name[promoter.range$gene.name %in% rownames(data$gene.exp)]

gene.list2 <- gene.lists[gene.lists %in% names(probe.per.promoter)]

n <- sum(ncol(data$gene.exp))
nfolds<-5
lambda.rule <- "lambda.min"
enhancer.range=1e7
library(parallel)
n_total <- length(gene.list2)
sub.gene.list <- gene.list2

# ── 输出准备 + 断点续跑 ──
output_dir <- "../../outputs/phase1_table1/geneEXPLORE"
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)
out_path <- file.path(output_dir, "predictions.tsv")
progress_path <- file.path(output_dir, "progress.json")
summary_path <- file.path(output_dir, "summary.json")

existing <- read_predictions(out_path)
completed_genes <- unique(as.character(existing$gene_id))
is_resume <- length(completed_genes) > 0
if (is_resume) {
  cat(sprintf("\n[RESUME] %d genes already done, skipping\n", length(completed_genes)))
}

last_progress <- load_progress(progress_path)
if (!is.null(last_progress)) {
  cat(sprintf(
    "[PROGRESS] last gene=%s, index=%s, stage=%s, updated_at=%s\n",
    ifelse(is.null(last_progress$gene_id), "NA", last_progress$gene_id),
    ifelse(is.null(last_progress$gene_index), "NA", as.character(last_progress$gene_index)),
    ifelse(is.null(last_progress$stage), "NA", last_progress$stage),
    ifelse(is.null(last_progress$updated_at), "NA", last_progress$updated_at)
  ))
  if (!is.null(last_progress$gene_id) && !(last_progress$gene_id %in% completed_genes) &&
      identical(last_progress$stage, "gene_running")) {
    cat(sprintf("[PROGRESS] gene %s was interrupted and will be recomputed from scratch\n", last_progress$gene_id))
  }
}

# 过滤已完成的基因；glmnet 不支持 epoch/fold 级恢复，因此按 gene 级恢复最稳妥
sub.gene.list <- gene.list2[!gene.list2 %in% completed_genes]
session_total <- length(sub.gene.list)

outfile_mode <- if (file.exists(out_path) && file.info(out_path)$size > 0) "a" else "w"
outfile <- file(out_path, outfile_mode)
if (outfile_mode == "w") {
  writeLines("gene_id\tmean_r2", outfile)
  flush(outfile)
}

r2 <- c()
r2.name <- c()

if (session_total > 0) {
  pb <- txtProgressBar(min = 0, max = session_total, style = 3)

  for (curi in seq_along(sub.gene.list)) {
    gene_id <- sub.gene.list[curi]
    save_progress(progress_path, list(
      experiment = "geneEXPLORE",
      cancer = study,
      stage = "gene_running",
      gene_id = gene_id,
      gene_index = curi,
      n_genes_total = n_total,
      n_genes_completed = length(completed_genes) + curi - 1,
      n_genes_remaining = session_total - curi + 1,
      updated_at = timestamp_now(),
      note = "glmnet on CPU resumes at gene-level; interrupted genes rerun from scratch"
    ))

    gene_result <- tryCatch({
      promoter.range1 <- promoter.range[promoter.range$gene.name == gene_id]
      candi.enhancer.range1 <- GRanges(
        seqnames = seqnames(promoter.range1),
        IRanges(
          start = start(ranges(promoter.range1)) - enhancer.range,
          end = end(ranges(promoter.range1)) + enhancer.range
        ),
        ene.name = promoter.range1$gene.name
      )
      probe.id <- unique(queryHits(findOverlaps(data$meth.range, candi.enhancer.range1)))
      y <- t(data$gene.exp[rownames(data$gene.exp) == gene_id, , drop = FALSE])
      x <- t(data$meth[probe.id, ])

      set.seed(1234)
      sam1 <- sample(rep(seq(nfolds), length = length(dup.unique.id)))
      dup.unique.foldid <- data.frame(patient.id = dup.unique.id, foldid = sam1)
      sam2 <- sample(rep(nfolds:1, length = sum(!dup.tf)))
      rest.foldid <- data.frame(patient.id = patient.id[!dup.tf], foldid = sam2)
      mergy.foldid <- rbind(dup.unique.foldid, rest.foldid)
      foldid <- mergy.foldid[match(patient.id, mergy.foldid$patient.id), "foldid"]
      x <- apply(x, 2, as.double)
      ny <- ncol(y)

      if (ny == 1) {
        y <- as.numeric(y)
        cv.fit <- cv.glmnet(x, y, keep = TRUE, alpha = 0.5, foldid = foldid)
        id <- which(cv.fit$lambda == cv.fit$lambda.min)
        if (var(cv.fit$fit.preval[, id]) != 0) {
          R2 <- cor(cv.fit$fit.preval[, id], y)^2
        } else {
          R2 <- 0
        }
      } else {
        sR2 <- rep(0, ny)
        for (i in seq_len(ny)) {
          y.m <- as.numeric(y[, i])
          cv.fit <- cv.glmnet(x, y.m, keep = TRUE, alpha = 0.5, foldid = foldid)
          id <- which(cv.fit$lambda == cv.fit$lambda.min)
          if (var(cv.fit$fit.preval[, id]) != 0) {
            sR2[i] <- cor(cv.fit$fit.preval[, id], y.m)^2
          } else {
            sR2[i] <- 0
          }
        }
        R2 <- max(sR2)
      }

      list(ok = TRUE, r2 = R2)
    }, error = function(e) {
      list(ok = FALSE, error = conditionMessage(e))
    })

    if (!isTRUE(gene_result$ok)) {
      cat(sprintf("\n[WARN] gene %s failed: %s\n", gene_id, gene_result$error))
      save_progress(progress_path, list(
        experiment = "geneEXPLORE",
        cancer = study,
        stage = "gene_failed",
        gene_id = gene_id,
        gene_index = curi,
        n_genes_total = n_total,
        n_genes_completed = length(completed_genes) + length(r2),
        n_genes_remaining = session_total - curi,
        updated_at = timestamp_now(),
        error = gene_result$error
      ))
      setTxtProgressBar(pb, curi)
      next
    }

    R2 <- gene_result$r2
    r2.name <- c(r2.name, gene_id)
    r2 <- c(r2, R2)
    writeLines(paste(gene_id, R2, sep = "\t"), outfile)
    flush(outfile)
    save_progress(progress_path, list(
      experiment = "geneEXPLORE",
      cancer = study,
      stage = "gene_done",
      gene_id = gene_id,
      gene_index = curi,
      n_genes_total = n_total,
      n_genes_completed = length(completed_genes) + length(r2),
      n_genes_remaining = session_total - curi,
      last_r2 = round(R2, 6),
      updated_at = timestamp_now()
    ))
    setTxtProgressBar(pb, curi)
  }

  close(pb)
} else {
  cat("All genes already done.\n")
}
close(outfile)

# ── 去重排序 ──
all_data <- read.table(out_path, header=TRUE, sep="\t", stringsAsFactors=FALSE)
all_data <- all_data[!duplicated(all_data$gene_id), ]
all_data <- all_data[order(all_data$gene_id), ]
write.table(all_data, out_path, sep="\t", row.names=FALSE, quote=FALSE)

n_total <- length(gene.lists[gene.lists %in% names(probe.per.promoter)])
n_completed <- nrow(all_data)
n_failed <- n_total - n_completed
r2_vals <- all_data$mean_r2

cat(sprintf("\nDone. %d genes → %s\n", n_completed, out_path))
cat(sprintf("  Total: %d | Completed: %d | Failed: %d\n", n_total, n_completed, n_failed))
cat(sprintf("  Mean R²: %.4f | Median: %.4f\n", mean(r2_vals), median(r2_vals)))

# ── summary.json ──
elapsed <- round(as.numeric(difftime(Sys.time(), start_time, units="hours")), 2)
summ <- list(
  experiment = "geneEXPLORE",
  cancer = study,
  figure = "Table 1",
  n_genes_total = n_total,
  n_genes_completed = n_completed,
  n_genes_failed = n_failed,
  mean_r2 = safe_round_stat(r2_vals, mean),
  median_r2 = safe_round_stat(r2_vals, median),
  std_r2 = safe_round_stat(r2_vals, sd),
  max_r2 = safe_round_stat(r2_vals, max),
  min_r2 = safe_round_stat(r2_vals, min),
  wilcoxon_p_value_vs_DeepMethyGene = NULL,
  wall_clock_hours = elapsed,
  device = "CPU single-thread (R glmnet Fortran)",
  date_completed = format(Sys.Date(), "%Y-%m-%d"),
  assignee = "",
  notes = if (is_resume) {
    "resumed from previous session; progress tracked at gene-level because glmnet CPU training is not resumable within a gene"
  } else {
    "progress tracked at gene-level because glmnet CPU training is not resumable within a gene"
  }
)
save_progress(progress_path, list(
  experiment = "geneEXPLORE",
  cancer = study,
  stage = "completed",
  n_genes_total = n_total,
  n_genes_completed = n_completed,
  n_genes_failed = n_failed,
  mean_r2 = safe_round_stat(r2_vals, mean),
  updated_at = timestamp_now()
))

summ_file <- file(summary_path, "w")
writeLines(toJSON(summ, pretty=TRUE, auto_unbox=TRUE), summ_file)
close(summ_file)
