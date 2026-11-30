args <- commandArgs(trailingOnly = TRUE)

t_obs    <- as.numeric(args[1])
n_sample <- as.integer(args[2])
conf     <- as.numeric(args[3])
b_max    <- as.integer(args[4])

library(fcci)

# b = 0, 1, ..., b_max
b_vals <- 0:b_max

x_total <- as.integer(t_obs * n_sample)

upper <- sapply(b_vals, function(b) {
  
  b_total <- b * n_sample
  
  ci <- confint_pois(
    n = x_total,
    b = b_total,
    cl = conf
  )
  
  # Convert total-signal upper bound back to lambda
  ci[2] / n_sample
})

# Return comma-separated upper limits
cat(paste(upper, collapse = ","))