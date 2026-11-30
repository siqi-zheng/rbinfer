library(fcci)

args <- commandArgs(trailingOnly = TRUE)

n  <- as.numeric(args[1])
b  <- as.numeric(args[2])
cl <- as.numeric(args[3])

ci <- confint_pois(n = n, b = b, cl = cl)

# Return lower and upper limits as plain text
cat(ci[1], ci[2], sep = ",")
