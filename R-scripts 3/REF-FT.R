# Reflection Spektroscopy (REF)
# Determination of layer thickness based on reflection spectra
# using Fourier transformation
# and plotting of the data as nd vs power spectrum
#
# Based on scripts written by Jan P. Tschopp, Livio Ciorciaro and Erich Meister


# Clean up
rm(list=ls())

##########################################################

# Konstanten
c <- 299792458 # in m/s

##########################################################

# FFT function
fft_half <- function(s, dist){	# s:Signal, dist: signal distance of points
    t.NQ <- 1/(dist*2)	    # Nyquist time (s)
    N <- length(s)          # number of data points in s(ny)
    S <- fft(s) [1:(N/2+1)]	# FastFT and take only first half of the spectrum (as it is symmetric)
    t <- seq(from=0, to=t.NQ, length=length(S)) # time vector
    list("Time"=t, "Complex"=S, "Real"=Re(S), "Imag"=Im(S), "Abs"=abs(S), "Power"=(abs(S))^2)
}

##########################################################

# Get info about files

dataset <- as.numeric(readline(prompt="Do you want to analyse a single file (0) or a set of files (1): "))

# Read data
if (!dataset){
    nspec <- 1
    header <- as.numeric(readline(prompt="Please enter the number of header lines: \n"))
    data <- read.table(file.choose(), skip=header)
}else{

    common_name <- readline(prompt="Please enter (common) file name: \n")
    header <- as.numeric(readline(prompt="Please enter the number of header lines: \n"))
    files <- list.files('.',pattern=common_name)
    nspec <- length(files)

    data <- data.frame(double(),double())
    for (i in 1:nspec){
        data <- rbind(data, read.table(files[i], skip=header))
    }
}


##########################################################

# Create data matrix SM

x <- data[,1]
y <- data[,2]
freq <- rev(c/(x[1:2048]*1e-9))
SM <- matrix(rev(y), nrow=2048, ncol=nspec, byrow=FALSE)

##########################################################

# Plot all spectra (raw spectra)

matplot(freq/1e12, SM, type="l", col=colorRampPalette(c("blue","pink"))(nspec), lty=1, pch=21,
  xlab=expression(paste(nu," / THz")),
  ylab="Signal"
)
mtext(sprintf("raw data, %g spectra", nspec), side=3, line=1, adj=0)

##########################################################

# Select data range for analysis

lower <- as.numeric(readline(prompt="Select data range for evaluation. Please enter in THz.\nLower limit: "))*1e12
upper <- as.numeric(readline(prompt="Upper limit: "))*1e12

freq_sel <- freq[which(freq > lower & freq < upper)]
SM_sel <- matrix(SM[which(freq > lower & freq < upper),], nrow=length(which(freq > lower & freq < upper)), ncol=nspec, byrow=FALSE)

matplot(freq_sel/1e12, SM_sel, type="l", col=colorRampPalette(c("blue","pink"))(nspec), lty=1, pch=21,
  xlab=expression(paste(nu," / THz")),
  ylab="Signal"
)

##########################################################

# Fourier transform

zerofilling <- as.numeric(readline(prompt="Please enter extend of zerofilling (1 means same number of zeros as datapoints, 2 means twice the number of zeros): "))

# Interpolation to achive evenly spaced frequency and intensity vectors (otherwise fft is not possible)
# Discret Fourie transform
freq_interpol <- approx(freq_sel, SM_sel[,1], n=length(freq_sel))$x
SM_interpol <- matrix(0, nrow=nrow(SM_sel), ncol=ncol(SM_sel))
fft_data <- list()

for (i in 1:nspec){
    SM_interpol[,i] <- approx(freq_sel, SM_sel[,i], n=length(freq_sel))$y

    SM_interpol[,i] <- SM_interpol[,i]-mean(SM_interpol[,i]) #to reduce large peak at 0

    fft_data[[i]] <- fft_half(c(SM_interpol[,i], rep(SM_interpol[,i]*0,zerofilling)), diff(freq_interpol)[1])
}

nd <- fft_data[[1]]$Time*c/2*1e6

power_spec <- matrix(0, nrow=length(nd), ncol=nspec)
for (i in 1:nspec){
    power_spec[,i] <- fft_data[[i]]$Power
}

##########################################################

# Plotting of transformed data

if (askYesNo("Do you want to plot a selected nd range? (Default: 1 to 100 um)")){
  min.nd <- as.numeric(readline(prompt="Please enter lower limit in um: "))  # plot range minimum layer thickness
  max.nd <- as.numeric(readline(prompt="Please enter upper limit in um: "))  # plot range maximum layer thickness
}else{
    min.nd <- 1   # plot range minimum layer thickness
    max.nd <- 100 # plot range maximum layer thickness
}

matplot(nd, power_spec, type="l", col=colorRampPalette(c("blue","pink"))(nspec), lty=1, pch=21,
  xlab=expression(paste("nd / ", mu, "m", sep="")),
  ylab="a.u.",
  xlim=c(min.nd, max.nd)
)

if (dataset){
    readline(prompt="Press Enter to continue.")
    no.levels <- 20     # number of levels (contour lines)
    range <- which(nd>=min.nd & nd<=max.nd)
    nd_sel <- nd[range]
    power_spec_sel <- power_spec[range,]
    min.signal <- min(power_spec_sel)
    max.signal <- max(power_spec_sel)

    filled.contour(nd_sel, seq(1,nspec,1), power_spec_sel,
        xlim=c(min.nd, max.nd),
        ylim=c(1, nspec),
        zlim=c(min.signal, max.signal),
        xlab=expression(paste("nd / ", mu, "m", sep="")),
        ylab="spectrum no.",
        levels=seq(min.signal, max.signal, length.out=no.levels+1),
        color.palette=colorRampPalette(c("white","black","red")), # define color space
        plot.axes = {
            axis(1)
            axis(2)
            #axis(1, at=seq(200,900,20), labels=FALSE, tcl=-0.25) # draw additional ticks
            ### Draw contour lines, must be within plot.axis() for correct scaling
            #contour(lambda, seq(1,nspec,1), SM, add=TRUE,
            #  zlim=c(min.signal, max.signal),
            #  levels=seq(min.signal, max.signal, length.out=no.levels+1),
            #  drawlabels=FALSE,
            #  col="gray40")
        }
    )
}

##########################################################

# Peak analysis to find maximum and full width at half height
if (askYesNo("Do you want to perform peak analysis?")){
    lower <- as.numeric(readline(prompt="Indicate range for peak analysis. Please enter in um.\nLower limit: "))
    upper <- as.numeric(readline(prompt="Upper limit: "))

    nd_peak <- nd[which(nd > lower & nd < upper)]
    power_spec_peak <- matrix(power_spec[which(nd > lower & nd < upper),], nrow=length(which(nd > lower & nd < upper)), ncol=nspec, byrow=FALSE)
    maxima_nd <- numeric(nspec)
    fwhm <- numeric(nspec)
    for (i in 1:nspec){

        # find maxima
        peak_position <- which(power_spec_peak[,i] == max(power_spec_peak[,i]))
        maxima_nd[i] <- nd_peak[peak_position]

        # find fwhm to estimate error
        j <- peak_position
        while (power_spec_peak[j,i] > power_spec_peak[peak_position,i]/2){
            j <- j+1
        }
        fwhm[i] <- (nd_peak[which(power_spec_peak[,i] == power_spec_peak[j+1,i])] - maxima_nd[i])*2

    }

    print(data.frame(max=maxima_nd, fwhm=fwhm))
}
