library(fcci)

# Usage:
#   Rscript --vanilla example3point_fcci_table.R B CL T_MAX OUT_CSV
#
#   B      : total expected background  n_sample * b
#   CL     : confidence level for the Feldman-Cousins interval
#   T_MAX  : largest total count needed
#   OUT_CSV: output file with columns t, lower, upper
#
# Limits are for the TOTAL signal mean n_sample * lambda (divide by n_sample
# on the Python side), exactly as in example3point1.R.

args <- commandArgs(trailingOnly = TRUE)

B     <- as.numeric(args[1])
cl    <- as.numeric(args[2])
t_max <- as.integer(args[3])
out   <- args[4]

rows <- lapply(0:t_max, function(t) {
  ci <- confint_pois(n = t, b = B, cl = cl)
  data.frame(t = t, lower = unname(ci[1]), upper = unname(ci[2]))
})

write.csv(do.call(rbind, rows), out, row.names = FALSE)
cat("OK", nrow(do.call(rbind, rows)), "rows\n")
