library(fcci)
library(parallel)

# ── 1. Read arguments from Python ─────────────────────────────────────────────
args      <- commandArgs(trailingOnly = TRUE)
input_csv <- args[1]

params <- read.csv(input_csv)
cat(paste("Loaded", nrow(params), "parameter sets.\n"))

# ── 2. Parallel setup ──────────────────────────────────────────────────────────
num_cores <- max(1, detectCores() - 1)
cl <- makeCluster(num_cores)
clusterEvalQ(cl, library(fcci))
cat(paste("Running on", num_cores, "cores...\n"))

# ── 3. Loop over each row ──────────────────────────────────────────────────────
for (row_i in seq_len(nrow(params))) {
  
  n_obs_i <- params$n_obs[row_i]
  b_exp_i <- params$b_exp[row_i]
  conf_i  <- params$conf[row_i]
  
  individual_csv <- paste0("fc_intervals_", n_obs_i, "_", b_exp_i, ".csv")
  
  # ── Safety net: skip if CSV already exists (shouldn't happen since
  #    Python only passes rows with missing CSVs, but just in case) ───────────
  if (file.exists(individual_csv)) {
    cat(paste0("  [", row_i, "/", nrow(params), "] Skipping — '",
               individual_csv, "' already exists.\n"))
    next
  }
  
  cat(paste0("  [", row_i, "/", nrow(params), "] Running ",
             "n_obs=", n_obs_i,
             " b_exp=", b_exp_i,
             " conf=", conf_i, "\n"))
  
  clusterExport(cl, varlist = c("n_obs_i", "b_exp_i", "conf_i"),
                envir = environment())
  
  results_list <- parLapply(cl, 0:n_obs_i, function(i) {
    res <- fcci::confint_pois(n = i, b = b_exp_i, cl = conf_i)
    return(c(obs = i, bkg = b_exp_i, lower = res[1], upper = res[2]))
  })
  
  results_df <- as.data.frame(do.call(rbind, results_list))
  results_df$conf <- conf_i
  
  write.csv(results_df, individual_csv, row.names = FALSE)
  cat(paste0("    Saved: '", individual_csv, "'\n"))
}

# ── 4. Stop cluster ────────────────────────────────────────────────────────────
stopCluster(cl)
cat("Cluster stopped.\n")