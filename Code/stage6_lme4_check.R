# 6.4 Doi chieu lme4: cung du lieu, cung cong thuc, REML. Chay: Rscript stage6_lme4_check.R Stage6_Outputs
suppressMessages({library(lme4)})
args <- commandArgs(TRUE); out <- ifelse(length(args) > 0, args[1], "Stage6_Outputs")
d <- read.csv(file.path(out, "primary_model_data.csv"), stringsAsFactors = FALSE)
d$group <- relevel(factor(d$group), ref = "Control")
res <- list()
for (ds in unique(d$dataset)) for (v in unique(d$var)) {
  x <- d[d$dataset == ds & d$var == v, ]
  cv <- c(if (!anyNA(x$age) && length(unique(x$age)) > 1) "age",
          if (!anyNA(x$sex) && length(unique(x$sex)) > 1) "factor(sex)")
  f <- as.formula(paste("y ~ group", if (length(cv)) paste("+", paste(cv, collapse = "+")), "+ (1|subject)"))
  m <- lmer(f, data = x, REML = TRUE, control = lmerControl(optimizer = "bobyqa"))
  b <- fixef(m); V <- as.matrix(vcov(m)); nm <- names(b)
  for (cn in list(c("PD_OFF_vs_Control","PD_OFF",""), c("PD_ON_vs_Control","PD_ON",""), c("PD_ON_vs_PD_OFF","PD_ON","PD_OFF"))) {
    L <- setNames(rep(0, length(b)), nm); L[paste0("group", cn[2])] <- 1
    if (cn[3] != "") L[paste0("group", cn[3])] <- -1
    est <- sum(L * b); se <- sqrt(as.numeric(t(L) %*% V %*% L)); z <- est / se
    res[[length(res) + 1]] <- data.frame(dataset = ds, var = v, contrast = cn[1], beta_R = est, se_R = se,
      p_R = 2 * pnorm(-abs(z)), var_subject_R = as.numeric(VarCorr(m)$subject[1]))
  }
}
write.csv(do.call(rbind, res), file.path(out, "lme4_primary_results.csv"), row.names = FALSE)
cat("lme4 xong\n")
