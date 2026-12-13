'''Auxiliary functions:

   ComputeError    Pearson rho, RMSE, MAE, CAE
   Iterable        Is an object iterable?
   IsIterable      Is an object iterable and not a string?
   FilterValidLib  Restrict library indices to validLib, validate size
   ExclusionMask   Boolean mask of excluded (pred, lib) neighbor pairs
   SMapEffectiveNeighbors      Effective neighbor count of S-Map weights
   SMapUnderDeterminedCounts   Predictions with fewer than E+1 neighbors
   SMapUnderDeterminedMessage  Warning text for those predictions
   SurrogateData   ebisuzaki, random shuffle, seasonal
   PlotObsPred     Plot observations & predictions
   PlotCoef        Plot s-map coefficients
   Examples        Canonical examples
'''

# Python distribution modules
from math   import floor, pi, cos
from cmath  import exp
from random import sample, uniform, normalvariate

# Community modules
from numpy             import absolute, any, arange, corrcoef, fft, isfinite
from numpy             import mean, nan, ptp, std, sqrt, zeros
from numpy             import array, asarray, broadcast_shapes, full, isin
from pandas            import DataFrame
from scipy.interpolate import UnivariateSpline
from matplotlib.pyplot import show

# Local modules
import pyEDM.API as EDM
from .LoadData import sampleData

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def ComputeError( obs, pred, digits = 6 ):
    '''Pearson rho, MAE, CAE, RMSE
       Remove nan from obs, pred for corrcoeff.
    '''

    notNan = isfinite( pred )
    if any( ~notNan ) :
        pred = pred[ notNan ]
        obs  = obs [ notNan ]

    notNan = isfinite( obs )
    if any( ~notNan ) :
        pred = pred[ notNan ]
        obs  = obs [ notNan ]

    if len( pred ) < 5 :
        msg = f'ComputeError(): Not enough data ({len(pred)}) to ' +\
               ' compute error statistics.'
        print( msg )
        return { 'rho' : nan, 'MAE' : nan, 'RMSE' : nan }

    rho    = round( corrcoef( obs, pred )[0,1], digits )
    err    = obs - pred
    absErr = absolute( err )
    MAE    = round( absErr.max(), digits )
    CAE    = round( absErr.sum(), digits )
    RMSE   = round( sqrt( mean( err**2 ) ), digits )

    D = { 'rho' : rho, 'MAE' : MAE, 'CAE' : CAE, 'RMSE' : RMSE }

    return D

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def Iterable( obj ):
    '''Is an object iterable?'''

    try:
        it = iter( obj )
    except TypeError: 
        return False
    return True

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def IsIterable( obj ):
    '''Is an object iterable and not a string?'''

    if Iterable( obj ) :
        if isinstance( obj, str ) :
            return False
        else :
            return True
    return False

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def FilterValidLib( libIndex, validLib, nData, knn, caller ):
    '''Restrict library row indices to those flagged in validLib.

       libIndex : library row indices (lib_i), order is preserved
       validLib : boolean vector over all nData data rows
       nData    : number of data rows, validLib is indexed against it
       knn      : minimum valid library size : knn neighbors must exist
       caller   : label prefixed to errors, e.g. "SMap: FindNeighbors()",
                  so the message names the routine the user is running

       Returns ndarray of valid library indices. Raises ValueError if
       none remain, or if fewer than knn remain.
    '''
    # validLib boolean vector -> data row indices
    validLibIndex = arange( nData )[ validLib ]

    # isin keeps libIndex order and is O(N log N), not O(N^2) as the
    # equivalent `i in validLibIndex` list comprehension.
    libArray   = array( libIndex, dtype = int )
    libIndexOK = libArray[ isin( libArray, validLibIndex ) ]

    if len( libIndexOK ) == 0 :
        raise ValueError(
            f'{caller} : '
            'No valid library points found. '
            'All library points excluded by validLib.' )

    if len( libIndexOK ) < knn :
        # Invalid embedding/library specification.
        # The valid library (after validLib / nan removal) has fewer than
        # knn points: knn nearest neighbors do not exist for any prediction.
        raise ValueError(
            f'{caller} : valid library size '
            f'{len( libIndexOK )} is less than knn={knn}. '
            'Reduce knn to at most the valid library size, or widen '
            'validLib / check the library for nan.' )

    return libIndexOK

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def ExclusionMask( predIndex, libIndex, exclusionRadius, libOverlap ):
    '''Boolean mask, True where a (pred, lib) pair is excluded as neighbor.

       predIndex       : (N_pred,) prediction row indices
       libIndex        : library row indices : (N_lib,) to mask against
                         every library row, or (N_pred, k) neighbor rows
       exclusionRadius : > 0 excludes |pred - lib| <= exclusionRadius,
                         which also removes the self-match. Callers pass
                         0 when radius exclusion is not needed.
       libOverlap      : if exclusionRadius is 0, exclude only the
                         self-match ( pred == lib ) when lib and pred overlap

       Returns mask of shape ( N_pred, N_lib ) or ( N_pred, k ). All False
       if neither exclusion applies.
    '''
    predCol  = asarray( predIndex )[ :, None ]  # (N_pred, 1) broadcasts
    libIndex = asarray( libIndex )

    if exclusionRadius > 0 :
        return absolute( predCol - libIndex ) <= exclusionRadius

    if libOverlap :
        return predCol == libIndex

    return zeros( broadcast_shapes( predCol.shape, libIndex.shape ),
                  dtype = bool )

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def SMapEffectiveNeighbors( weights ):
    '''Effective number of neighbors (sum w)^2 / sum w^2 of S-Map weights.

       weights : (N_pred, k) S-Map weights, zero for slots that carry no
                 fit : padding, excluded pairs, nan targets.

       The count of neighbors that carry each local linear fit. Equal
       weights give the neighbor count, a single dominant weight gives 1.
       Below E+1 the local model has more coefficients than effective data
       points : it is under-determined. nan where every weight is 0.
    '''
    weights   = asarray( weights, dtype = float )
    weightSum = weights.sum( axis = -1 )
    sqrSum    = ( weights * weights ).sum( axis = -1 )
    carried   = sqrSum > 0

    effective = full( sqrSum.shape, nan )
    effective[ carried ] = weightSum[ carried ] ** 2 / sqrSum[ carried ]

    return effective

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def SMapUnderDeterminedCounts( effective, nDim ):
    '''( nUnderDetermined, nPredictions ) along the last axis of effective
       neighbors.

       nUnderDetermined : predictions with fewer than nDim = E+1 effective
                          neighbors
       nPredictions     : predictions made, finite effective neighbors. nan
                          entries are predictions that were not made.
    '''
    effective = asarray( effective )
    return ( effective < nDim ).sum( axis = -1 ), \
           isfinite( effective ).sum( axis = -1 )

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def SMapUnderDeterminedMessage( label, nDim, thetas, nUnderDetermined,
                                nPredictions, maxListed = 5 ):
    '''Warning text for S-Map predictions with fewer than E+1 effective
       neighbors, or None if there are none.

       label            : routine named in the message, e.g.
                          "SMap: Project()"
       nDim             : E+1
       thetas           : theta of each entry of the two counts
       nUnderDetermined : predictions with fewer than nDim effective
                          neighbors, for each theta
       nPredictions     : predictions made, for each theta
       maxListed        : thetas named, the rest are elided
    '''
    nUnderDetermined = asarray( nUnderDetermined ).ravel()
    nPredictions     = asarray( nPredictions ).ravel()
    affected         = nUnderDetermined.nonzero()[ 0 ]

    if not len( affected ) :
        return None

    listed = [ f'theta={thetas[ i ]:g} : {nUnderDetermined[ i ]} of '
               f'{nPredictions[ i ]}'
               for i in affected[ : maxListed ] ]
    if len( affected ) > maxListed :
        listed.append( f'... {len( affected ) - maxListed} more thetas' )

    return ( f'{label} : predictions with fewer than E+1 = {nDim} '
             'effective neighbors, the local fit is under-determined and '
             'its coefficients are not meaningful '
             f'( {"; ".join( listed )} ). Consider a smaller theta.' )

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def SurrogateData( dataFrame     = None,
                   column        = None,
                   method        = 'ebisuzaki',
                   numSurrogates = 10,
                   alpha         = None,
                   smooth        = 0.8,
                   outputFile    = None ):
    '''Three methods:

    random_shuffle :
      Sample the data with a uniform distribution.

    ebisuzaki :
      Journal of Climate. A Method to Estimate the Statistical Significance
      of a Correlation When the Data Are Serially Correlated.
      https://doi.org/10.1175/1520-0442(1997)010<2147:AMTETS>2.0.CO;2

      Presumes data are serially correlated with low pass coherence. It is:
      "resampling in the frequency domain. This procedure will not preserve
      the distribution of values but rather the power spectrum (periodogram).
      The advantage of preserving the power spectrum is that resampled series
      retains the same autocorrelation as the original series."

    seasonal :
      Presume a smoothing spline represents the seasonal trend.
      Each surrogate is a summation of the trend, resampled residuals,
      and possibly additive Gaussian noise. Default noise has a standard
      deviation that is the data range / 5.
    '''

    if dataFrame is None :
        raise RuntimeError( "SurrogateData() empty DataFrame." )

    if column is None :
        raise RuntimeError( "SurrogateData() must specify column." )

    # New dataFrame with initial time column
    df = DataFrame( dataFrame.iloc[ :,0 ] )

    if method.lower() == "random_shuffle" :
        for s in range( numSurrogates ) : # use pandas sample
            surr = dataFrame[ column ].sample(
                n = dataFrame.shape[0] ).to_numpy()
            df[ s + 1 ] = surr

    elif method.lower() == "ebisuzaki" :
        data          = dataFrame[ column ].to_numpy()
        n             = dataFrame.shape[0]
        n2            = floor( n/2 )
        mu            = mean   ( data )
        sigma         = std    ( data )
        a             = fft.fft( data )
        amplitudes    = absolute( a )
        amplitudes[0] = 0

        for s in range( numSurrogates ) :
            thetas      = [ 2 * pi * uniform( 0, 1 ) for x in range( n2 - 1 )]
            revThetas   = thetas[::-1]
            negThetas   = [ -x for x in revThetas ]
            angles      = [0] + thetas + [0] + negThetas
            surrogate_z = [ A * exp( complex( 0, theta ) )
                            for A, theta in zip( amplitudes, angles ) ]

            if n % 2 == 0 : # even length
                surrogate_z[-1] = complex( sqrt(2) * amplitudes[-1] *
                                           cos( 2 * pi * uniform(0,1) ) )

            ifft = fft.ifft( surrogate_z ) / n

            realifft = [ x.real for x in ifft ]
            sdevifft = std( realifft )

            # adjust variance of surrogate time series to match original
            scaled = [ sigma * x / sdevifft for x in realifft ]

            df[ s + 1 ] = scaled

    elif method.lower() == "seasonal" :
        y = dataFrame[ column ].to_numpy()
        n = dataFrame.shape[0]

        # Presume a spline captures the seasonal cycle
        x      = arange( n )
        spline = UnivariateSpline( x, y )
        spline.set_smoothing_factor( smooth )
        y_spline = spline( x )

        # Residuals of the smoothing
        residual = list( y - y_spline )

        # spline plus shuffled residuals plus Gaussian noise
        noise = zeros( n )

        # If no noise specified, set std dev to data range / 5
        if alpha is None :
            alpha = ptp( y ) / 5

        for s in range( numSurrogates ) :
            noise = [ normalvariate( 0, alpha ) for z in range( n ) ]

            df[ s + 1 ] = y_spline + sample( residual, n ) + noise

    else :
        raise RuntimeError( "SurrogateData() invalid method." )

    df = df.round( 8 ) # Should be a parameter

    # Rename columns
    columnNames = [ column + "_" + str( c + 1 )
                    for c in range( numSurrogates ) ]

    columnNames.insert( 0, df.columns[0] ) # insert time column name

    df.columns = columnNames

    if outputFile :
        df.to_csv( outputFile, index = False )

    return df

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def PlotObsPred( df, dataName = "", E = 0, Tp = 0, block = True ):
    '''Plot observations and predictions'''

    # stats: {'MAE': 0., 'RMSE': 0., 'rho': 0. }
    stats = ComputeError( df['Observations'], df['Predictions' ] )

    title = dataName + "\nE=" + str(E) + " Tp=" + str(Tp) +\
            "  ρ="   + str( round( stats['rho'],  3 ) )   +\
            " RMSE=" + str( round( stats['RMSE'], 3 ) )

    time_col = df.columns[0]

    df.plot( time_col, ['Observations', 'Predictions'],
             title = title, linewidth = 3 )

    show( block = block )

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def PlotCoeff( df, dataName = "", E = 0, Tp = 0, block = True ):
    '''Plot S-Map coefficients'''

    title = dataName + "\nE=" + str(E) + " Tp=" + str(Tp) +\
            "  S-Map Coefficients"

    time_col = df.columns[0]

    # Coefficient columns can be in any column
    coef_cols = [ x for x in df.columns if time_col not in x ]

    df.plot( time_col, coef_cols, title = title, linewidth = 3,
             subplots = True )

    show( block = block )

#------------------------------------------------------------------------
#------------------------------------------------------------------------
def Examples():
    '''Canonical EDM API examples'''

    def RunEDM ( cmd ):
        print(cmd)
        print()
        df = eval( 'EDM.' + cmd )
        return df

    sampleDataNames = \
        ["TentMap","TentMapNoise","circle","block_3sp","sardine_anchovy_sst"]

    for dataName in sampleDataNames :
        if dataName not in sampleData:
            raise Exception( "Examples(): Failed to find sample data " + \
                             dataName + " in EDM package" )

    #---------------------------------------------------------------
    cmd = str().join(['EmbedDimension( dataFrame = sampleData["TentMap"],',
                      ' columns = "TentMap", target = "TentMap",',
                      ' lib = [1, 100], pred = [201, 500] )'])
    RunEDM( cmd )

    #---------------------------------------------------------------
    cmd = str().join(['PredictInterval( dataFrame = sampleData["TentMap"],',
                      ' columns = "TentMap", target = "TentMap",'
                      ' lib = [1, 100], pred = [201, 500], E = 2 )'])
    RunEDM( cmd )

    #---------------------------------------------------------------
    cmd = str().join(
        ['PredictNonlinear( dataFrame = sampleData["TentMapNoise"],',
         ' columns = "TentMap", target = "TentMap", '
         ' lib = [1, 100], pred = [201, 500], E = 2 )'])
    RunEDM( cmd )

    #---------------------------------------------------------------
    # Tent map simplex : specify multivariable columns embedded = True
    cmd = str().join(['Simplex( dataFrame = sampleData["block_3sp"],',
                      ' columns="x_t y_t z_t", target="x_t",'
                      ' lib = [1, 99], pred = [100, 195],',
                      ' E = 3, embedded = True, showPlot = True )'])
    RunEDM( cmd )

    #---------------------------------------------------------------
    # Tent map simplex : Embed column x_t to E=3, embedded = False
    cmd = str().join(['Simplex( dataFrame = sampleData["block_3sp"],',
                      ' columns = "x_t", target = "x_t",',
                      ' lib = [1, 99], pred = [105, 190],',
                      ' E = 3, showPlot = True )'])
    RunEDM( cmd )

    #---------------------------------------------------------------
    cmd = str().join(['Multiview( dataFrame = sampleData["block_3sp"],',
                      ' columns = "x_t y_t z_t", target = "x_t",',
                      ' lib = [1, 100], pred = [101, 198],',
                      ' D = 0, E = 3, Tp = 1, multiview = 0,',
                      ' trainLib = False, showPlot = True ) '])
    RunEDM( cmd )

    #---------------------------------------------------------------
    # S-map circle : specify multivariable columns embedded = True
    cmd = str().join(['SMap( dataFrame = sampleData["circle"],',
                      ' columns = ["x", "y"], target = "x",'
                      ' lib = [1, 100], pred = [110, 190], theta = 4, E = 2,',
                      ' verbose = False, showPlot = True, embedded = True )'])
    RunEDM( cmd )

    #---------------------------------------------------------------
    cmd = str().join(['CCM( dataFrame = sampleData["sardine_anchovy_sst"],',
                      ' columns = "anchovy", target = "np_sst",',
                      ' libSizes = [10, 70, 10], sample = 50,',
                      ' E = 3, Tp = 0, verbose = False, showPlot = True )'])
    RunEDM( cmd )
