from enum import IntFlag

class TempFitFlag(IntFlag):
    """
    Class to hold the flags for the TempFit algorithm.
    """

    # NOTE: Keep this consistent with the flags in datamodel.ga.TempFitFlag

    OK = 0                          # No flags
    BADINIT = 1 << 0                # Initial values are outside bounds or other problems
    NOCONVERGE = 1 << 1             # No convergence
    BADCONVERGE = 1 << 2            # Convergence to a bad solution
    MAXITER = 1 << 3                # Maximum iterations reached
    PARAMEDGE = 1 << 4              # Template parameters at the bounds
    BADERROR = 1 << 5               # Errors could not be calculated
    BADCOV = 1 << 6                 # Covariance matrix could not be calculated
    UNLIKELYPRIOR = 1 << 7          # Unlikely prior
    GUESSMULTIMODAL = 1 << 8        # "log L(RV) or log L(T_eff) during guess is multimodal"
    RVFITMULTIMODAL = 1 << 9        # "log L(RV) around best fit is multimodal"
    NODATA = 1 << 10                # No data to fit, possibly missing 2d output
    NORVPOLISH = 1 << 11            # RV polishing step failed or not performed
    NOCOLOR = 1 << 12               # No broadband color available to constrain the fit
    NOPHOTOMETRY = 1 << 13          # No broadband photometry available at all
    NOFLUXSCALE = 1 << 14           # Absolute flux scale could not be determined, the flux is not calibrated to photometry
    NOSIGNAL = 1 << 15              # The median flux of all exposures is negative, in at least one of the arms

    @staticmethod
    def get_names(flags):
        """
        Return the list of the names of the flags set in `flags`.
        """

        return [ f.name for f in TempFitFlag if f.value & flags != 0 ]
