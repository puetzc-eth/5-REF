#----------------------------------------------
# R
# Experiment REF: Layer Thickness Determination
# Non-linear regression to white-light interference spectrum
# Auhtor: E. Meister, 2010ff
#---------------------------------------------- 

rm(list = ls()) # rmove all objects from workspace

# Filenames of reference spectrum and interference spectrum
infilename <- "WL_FLMS005871_3.txt"   # interference spectrum
infilename.ref <- "WL_FLMS005871_2.txt"   # reference spectrum (lamp)

# Read experimental data from files
data <- read.table(infilename, header=FALSE)
lambda.all <- data[,1]  # column 1 wavelength [nm]
s.all <- data[,2]       # column 2 signal
s.ref <- read.table(infilename.ref, header=FALSE)[,2]
s.all <- s.all / s.ref  # reference correction
wl.range <- which(lambda.all>350 & lambda.all<850)  # select useful wavelength range
lambda.all <- lambda.all[wl.range]
s.all <- s.all[wl.range]

# x-y-Plot:
par(las=1)

# Plot raw data
plot(lambda.all, s.all, type='l',
  xlab="wavelength (nm)", ylab="signal"
)
title("Raw data. Click zoom range (above left - below right)!");

print("Click zoom range (above left - below right)!")
coord1 <- locator(2)

# Plot zoomed range
plot(lambda.all, s.all, type='l',
  xlab="wavelength (nm)", ylab="signal",
  xlim=c(coord1$x[1],coord1$x[2]),
  ylim=c(coord1$y[2],coord1$y[1])
)
title("Raw data, zoomed.\nSelect exact fit range (click lambda1 - lambda2)!");

print("Select exact fit range (click lambda1 - lambda2)!")
coord2 <- locator(2)
w_ll <- coord2$x[1] # lower wavelength limit for curve fit
w_ul <- coord2$x[2] # upper wavelength limit for curve fit
range <- which(lambda.all >= w_ll & lambda.all <= w_ul)
lambda <- lambda.all[range]
s <- s.all[range]

# Fitbereich zeigen
print("Click two adjacent maxima (left - right)")

plot(lambda.all, s.all, type='l',
  xlab="wavelength (nm)", ylab="signal",
  xlim=c(w_ll,w_ul)
)
points(lambda, s, pch=21, bg="white", cex=0.8)
title("Click two adjacent maxima (left - right)!");
coord2 <- locator(2)
w1 <- coord2$x[1] # maximum 1
w2 <- coord2$x[2] # maximum 2
c.guess <- abs(0.5*w1*w2/(w2-w1))/1000
fitfunction <- "a+b*(1+cos(1000*4*pi*c/lambda-d))"  # <= the model function
startvalues <- list(a=3000, b=500, c=c.guess, d=0)

# Estimate fit parameters
model <- nls(
  paste("s ~ ",fitfunction,sep=""),
  start = startvalues, 
  trace = TRUE
)

# Model function and parameter estimates
print(summary(model)) 
a <- summary(model)$param[[1]][1]
b <- summary(model)$param[[2]][1]
c <- summary(model)$param[[3]][1]
d <- summary(model)$param[[4]][1]
sa <- summary(model)$param[[5]][1]
sb <- summary(model)$param[[6]][1]
sc <- summary(model)$param[[7]][1]
sd <- summary(model)$param[[8]][1]

# Calculate fitted curves from parameters
lambda.c <- seq(lambda[1], lambda[length(lambda)], length=500)
s.c <- predict(model, list(lambda=lambda.c))

oldpar <- par(no.readonly=TRUE)

# xy-plot
par(plt=c(0.2, 0.9, 0.6, 0.9), cex=0.8, las=1)
plot(lambda, s, type="n",
  ylim=c(min(s)-0.2*(max(s)-min(s)),max(s)+0.2*(max(s)-min(s))),
  xlab="wavelength / nm",
  ylab="signal\n"
)
lines(lambda.c, s.c, lwd=2)
points(lambda.all, s.all, pch=21, cex=0.8, bg="white")

# Some text
par(plt=c(0,1,0,1), new=TRUE)
plot(0, 0, type="n", axes=FALSE, xlim=c(0,1), ylim=c(0,1))
bla <- "REF folifit (Version R)\n"
text(0.1, 0.4, bla, cex=1.2, adj=c(0,1))

bla <- sprintf("File: %s", infilename)
bla <- sprintf("%s\n\n%s", bla, getwd())
bla <- sprintf("%s\n%s", bla, date())
text(0.1, 0.35, bla, cex=0.8, adj=c(0,1))

bla <- sprintf("Model: %s\n", fitfunction)
bla <- sprintf("%s\nFit range: %.2f ... %.2f nm (n=%g)", bla, min(lambda), max(lambda), length(s))
nparam <- summary(model)$df[1] # number of model parameters
paramnames <- names(summary(model)$param[,1]) # parameter names
for (i in 1:nparam) {
  par.mw <- summary(model)$param[i,1]
  par.sd <- summary(model)$param[i,2]
  bla <- sprintf("%s\n%s =  %.4f (%.4f)", bla, paramnames[i], par.mw, par.sd)
}
text(0.6, 0.35, bla, cex=0.8, adj=c(0,1))

par(oldpar)

# Save PDF
pdffilename <- paste(sep="", infilename, ".pdf")
dev.copy2pdf(file=pdffilename, height=7, width=7)

# Save files with model parameters and curves
fitparfilename <- paste(sep="", infilename, ".fitpar")
write.table(data.frame(summary(model)$param),
  file=fitparfilename, row.names=TRUE, col.names=TRUE, quote=FALSE)

fitdatfilename <- paste(sep="", infilename, ".fitdat")
write.table(data.frame(lambda.c,s.c),
  file=fitdatfilename, row.names=FALSE, col.names=FALSE, quote=FALSE)

print("The following files have been created:")
print(paste("PDF             :", paste(infilename, ".pdf", sep="")))
print(paste("Model parameters:", fitparfilename))
print(paste("fitted curves   :", fitdatfilename))

##################################################################

