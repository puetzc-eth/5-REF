# Reflection Spektroscopy (REF)
# - Normal plots of all spectra or of a subset of spectra
# - Contour plot with color-coded intensity
# Spectrometer: OceanOptics FLAME with 2048 Pixel
#
# To create a single file from all data files use:
#   Windows OS:         type *.txt > AllSpectra.dat (this command may be outdated)
#   Windows OS (>= Windows 7, with PowerShell):
#                       Get-Content *.txt | Set-Content AllSpectra.dat
#   Unix/Linux/Mac OS:  cat *.txt > AllSpectra.dat
#
# ERME, 2009-2019

rm(list = ls()) # Aufraeumen

########################################################################################

# Read data and create data matrix SM

data <- read.table("AllSpectra.dat", header=FALSE)
x <- data[,1]
y <- data[,2]
lambda <- x[1:2048]
nspec <- length(y)/2048
SM <- matrix(y, nrow=2048, ncol=nspec, byrow=FALSE)

########################################################################################

# Do a background correction

bg.spectrum <- SM[,79]  # select a spectrum as background
for (i in 1:nspec){
  SM[,i] <- SM[,i] - bg.spectrum  # subtract background
}

########################################################################################

# Plot all spectra (raw spectra)

matplot(lambda, SM, type="l", col=1, lty=1, pch=21,
  xlab=expression(paste(lambda," / nm")),
  ylab="Signal"
)
mtext(sprintf("raw data, %g spectra", nspec), side=3, line=1, adj=0)

dev.copy2pdf(file="PlotA.pdf", height=7, width=7)

print("Press ENTER to continue!")
scan()

########################################################################################

# Make a density plot, with/without contour lines

min.lambda <- 340   # plot range minimum wavelength
max.lambda <- 860   # plot range maximum wavelength
no.levels <- 20     # number of levels (contour lines) 
range <- which(lambda>=min.lambda & lambda<=max.lambda)
lambda <- lambda[range]
SM <- SM[range,]
min.signal <- min(SM)
max.signal <- max(SM)

filled.contour(lambda, seq(1,nspec,1), SM,
  xlim=c(min.lambda, max.lambda),
  ylim=c(1, nspec),
  zlim=c(min.signal, max.signal),
  xlab=expression(paste(lambda," / nm")),
  ylab="spectrum no.",
  levels=seq(min.signal, max.signal, length.out=no.levels+1),
  color.palette=colorRampPalette(c("white","black","red")), # define color space
  plot.axes = {
    axis(1)
    axis(2)
    axis(1, at=seq(200,900,20), labels=FALSE, tcl=-0.25) # draw additional ticks
    ### Draw contour lines, must be within plot.axis() for correct scaling
    #contour(lambda, seq(1,nspec,1), SM, add=TRUE,
    #  zlim=c(min.signal, max.signal),
    #  levels=seq(min.signal, max.signal, length.out=no.levels+1),
    #  drawlabels=FALSE,
    #  col="gray40")
   }
)

dev.copy2pdf(file="PlotB.pdf", height=7, width=7)



