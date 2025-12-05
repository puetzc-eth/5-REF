# Reflection Spektroscopy (REF)
# - Normal plots of all spectra
# - Contour plot with color-coded intensity
# Spectrometer: OceanOptics FLAME with 2048 Pixel
#
# ERME, 2009-2019
# Adapted by Nils Lorz based on a script from Angela Spadea to enable reading of a series of spectra without concatenating individual files before
# Execute script in the directory of the data files

rm(list = ls()) # Aufraeumen

########################################################################################

# Get info about files

common_name <- readline(prompt="Please enter common file name: \n")
#header <- 16
header <- as.numeric(readline(prompt="Please enter the number of header lines: \n"))
files <- list.files('.',pattern=common_name)
nspec <- length(files)

# Read data and skip file name if file does not exist

data <- data.frame(double(),double())
for (i in 1:nspec){
  data <- rbind(data, read.table(files[i], skip=header))
}

########################################################################################

# Create data matrix SM

x <- data[,1]
y <- data[,2]
lambda <- x[1:2048]
SM <- matrix(y, nrow=2048, ncol=nspec, byrow=FALSE)

########################################################################################

# Do a background correction if requested

if (askYesNo("Do you want to perform baseline correction?")){
  bg.nspec <- as.numeric(readline(prompt=paste("Please enter the number of spectrum for background correction (number between 1 and ", nspec, "):", sep="")))
  bg.spectrum <- SM[,bg.nspec]  # select a spectrum as background
  for (i in 1:nspec){
    SM[,i] <- SM[,i] - bg.spectrum  # subtract background
  }
}

########################################################################################

# Normalise data if requested

if (askYesNo("Perform normalisation?")){
  for (i in 1:nspec){
    SM[,i] <- SM[,i]/max(SM[,i])  # subtract background
  }
}

########################################################################################
# Plot all spectra (raw spectra)

matplot(lambda, SM, type="l", col=colorRampPalette(c("blue","pink"))(nspec), lty=1, pch=21,
  xlab=expression(paste(lambda," / nm")),
  ylab="Signal"
)
mtext(sprintf("raw data, %g spectra", nspec), side=3, line=1, adj=0)

dev.copy2pdf(file="PlotA.pdf", height=7, width=7)

readline(prompt="Press ENTER to continue!")

########################################################################################

# Set plot range

if (askYesNo("Do you want to plot a selected wavelength range as contour plot? (Default: 340 to 860 nm)")){
  min.lambda <- as.numeric(readline(prompt="Please enter lower limit in nm: "))  # plot range minimum wavelength
  max.lambda <- as.numeric(readline(prompt="Please enter upper limit in nm: "))  # plot range maximum wavelength
}else{
  min.lambda <- 340   # plot range minimum wavelength
  max.lambda <- 860   # plot range maximum wavelength
}

# Make a density plot, with/without contour lines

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
