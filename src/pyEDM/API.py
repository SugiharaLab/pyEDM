'''Interface to Empirical Dynamic Modeling (EDM) pyEDM'''

# Python distribution modules
from multiprocessing import get_context
from itertools       import repeat
from inspect         import signature
from warnings        import warn

# Community modules
from pandas import DataFrame, concat, read_csv
from matplotlib.pyplot import show, axhline

# Local modules
from .AuxFunc   import IsIterable, PlotObsPred, PlotCoeff, ComputeError
from .AuxFunc   import SMapUnderDeterminedCounts, SMapUnderDeterminedMessage
from .Simplex   import Simplex   as SimplexClass
from .SMap      import SMap      as SMapClass
from .SMapBatch import SMapBatch as SMapBatchClass
from .CCM       import CCM       as CCMClass
from .CCM_24    import CCM       as CCM_24_Class
from .Multiview import Multiview as MultiviewClass
import pyEDM.PoolFunc as PoolFunc

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def MakeBlock( dataFrame,
               E             = 0,
               tau           = -1,
               columnNames   = [],
               deletePartial = False ):

    raise RuntimeError( "MakeBlock() deprecated. Use Embed()." )

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def Embed( dataFrame     = None,
           E             = 0,
           tau           = -1,
           columns       = "",
           includeTime   = False,
           pathIn        = "./",
           dataFile      = None ):
           # deletePartial = False ):
    '''Takens time-delay embedding on columns via pandas DataFrame.shift()
       if includeTime True : insert dataFrame column 0 in first column
       nan will be present in |tau| * (E-1) rows.'''

    if E < 1 :
        raise RuntimeError( 'Embed(): E must be positive.' )
    if tau == 0 :
        raise RuntimeError( 'Embed(): tau must be non-zero.' )
    if not columns :
        raise RuntimeError( 'Embed(): columns required.' )
    if dataFile is not None:
        dataFrame = read_csv( pathIn + dataFile )
    if not isinstance( dataFrame, DataFrame ) :
        raise RuntimeError('Embed(): dataFrame is not a Pandas DataFrame.')

    if not IsIterable( columns ) :
        columns = columns.split() # Convert string to []

    for column in columns :
        if column not in dataFrame.columns :
            raise RuntimeError(f'Embed(): {column} not in dataFrame.')

    # Setup period shift vector for DataFrame.shift()
    # Note that DataFrame.shift() indices are opposite the tau convention
    shiftVec = [ i for i in range( 0, int( E * (-tau) ), -tau ) ]

    df = dataFrame[ columns ].shift( periods = shiftVec ).copy()

    # Replace shifted column names x with x(t-0), x(t-1)...
    # DataFrame.shift() appends _0, _1... or _0, _-1 ... to column names
    # Use rsplit to split the DataFrame.shift() names on the last _
    colNamePairs = [ s.rsplit( '_', 1 ) for s in df.columns ]
    if tau > 0 :
        newColNames = [ ''.join( [s[0],'(t+',s[1].replace('-',''),')'] ) \
                        for s in colNamePairs ]
    else :
        newColNames = [ ''.join( [s[0],'(t-',s[1],')'] ) for s in colNamePairs ]

    df.columns = newColNames

    if includeTime :
        # First column of time/index merged into df
        df = dataFrame.iloc[ :, [0] ].join( df )

    return df

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def Simplex( dataFrame       = None,
             columns         = "",
             target          = "",
             lib             = "",
             pred            = "",
             E               = 0,
             Tp              = 1,
             knn             = 0,
             tau             = -1,
             exclusionRadius = 0,
             embedded        = False,
             validLib        = [],
             noTime          = False,
             kdWorkers       = -1,
             generateSteps   = 0,
             generateConcat  = False,
             verbose         = False,
             showPlot        = False,
             ignoreNan       = True,
             returnObject    = False ):
    '''Simplex prediction of dataFrame target from columns.'''

    # Instantiate SimplexClass object
    #    Constructor assigns dataFrame to self, calls Validate(),
    #    CreateIndices(), and assigns targetVec, time
    S = SimplexClass( dataFrame       = dataFrame,
                      columns         = columns,
                      target          = target,
                      lib             = lib,
                      pred            = pred,
                      E               = E,
                      Tp              = Tp,
                      knn             = knn,
                      tau             = tau,
                      exclusionRadius = exclusionRadius,
                      embedded        = embedded,
                      validLib        = validLib,
                      noTime          = noTime,
                      kdWorkers       = kdWorkers,
                      generateSteps   = generateSteps,
                      generateConcat  = generateConcat,
                      ignoreNan       = ignoreNan,
                      verbose         = verbose )

    if generateSteps :
        S.Generate()
    else :
        S.tieBreak = True   # deterministic Simplex tie ordering (default)
        S.Run()

    if showPlot :
        PlotObsPred( S.Projection, "", S.E, S.Tp )

    if returnObject :
        return S
    else :
        return S.Projection

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def SMap( dataFrame       = None,
          columns         = "",
          target          = "",
          lib             = "",
          pred            = "",
          E               = 0,
          Tp              = 1,
          knn             = 0,
          tau             = -1,
          theta           = None,
          exclusionRadius = 0,
          solver          = None,
          embedded        = False,
          validLib        = [],
          noTime          = False,
          kdWorkers       = -1,
          generateSteps   = 0,
          generateConcat  = False,
          ignoreNan       = True,
          showPlot        = False,
          verbose         = False,
          returnObject    = False,
          warnUnderDetermined = True ):
    '''S-Map prediction of dataFrame target from columns.

       warnUnderDetermined : warn once if some predictions have fewer than
       E+1 effective neighbors, where the local linear fit is
       under-determined. Large theta does this. Not tied to verbose.'''

    # Validate solver if one was provided
    if solver is not None :
        supportedSolvers = [ 'function',  'lstsq',
                             'LinearRegression', 'SGDRegressor',
                             'Ridge',      'RidgeCV',
                             'Lasso',      'LassoCV',
                             'Lars',       'LarsCV',
                             'LassoLars',  'LassoLarsCV', 'LassoLarsIC',
                             'ElasticNet', 'ElasticNetCV',
                             'OrthogonalMatchingPursuit',
                             'OrthogonalMatchingPursuitCV' ]
        if not solver.__class__.__name__ in supportedSolvers :
            msg = f'SMap(): Invalid solver {solver.__name__}.\n' +\
                  f'Supported solvers: {supportedSolvers}'
            raise Exception( msg )

    # Instantiate SMapClass object
    #    Constructor assigns dataFrame to self, calls Validate(),
    #    CreateIndices(), and assigns targetVec, time
    S = SMapClass( dataFrame       = dataFrame,
                   columns         = columns,
                   target          = target,
                   lib             = lib,
                   pred            = pred,
                   E               = E,
                   Tp              = Tp,
                   knn             = knn,
                   tau             = tau,
                   theta           = theta,
                   exclusionRadius = exclusionRadius,
                   solver          = solver,
                   embedded        = embedded,
                   validLib        = validLib,
                   noTime          = noTime,
                   kdWorkers       = kdWorkers,
                   generateSteps   = generateSteps,
                   generateConcat  = generateConcat,
                   ignoreNan       = ignoreNan,
                   verbose         = verbose,
                   warnUnderDetermined = warnUnderDetermined )

    if generateSteps :
        S.Generate()
    else :
        S.Run()

    if showPlot :
        PlotObsPred( S.Projection,   "", S.E, S.Tp )
        PlotCoeff  ( S.Coefficients, "", S.E, S.Tp )

    if returnObject :
        return S
    else :
        SMapDict = { 'predictions'    : S.Projection,
                     'coefficients'   : S.Coefficients,
                     'singularValues' : S.SingularValues }
        return SMapDict

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def SMapBatch( dataFrame       = None,
               columns         = "",
               target          = "",
               lib             = "",
               pred            = "",
               E               = 0,
               Tp              = 1,
               knn             = 0,
               tau             = -1,
               theta           = None,
               exclusionRadius = 0,
               embedded        = False,
               validLib        = [],
               noTime          = False,
               ignoreNan       = True,
               verbose         = False,
               returnObject    = False,
               warnUnderDetermined = True ):
    '''Batched S-Map prediction of dataFrame target from columns.

       Solves the local linear models of all prediction rows together
       through the weighted normal equations, see SMapBatch.py. Same
       prediction as SMap() with the default solver.

       theta is a number or a sequence of numbers. A sequence shares the
       embedding and distances across thetas, which is much faster than a
       separate call for each theta.

       warnUnderDetermined : warn once per call if some predictions have
       fewer than E+1 effective neighbors, where the local linear fit is
       under-determined. Large theta does this. Not tied to verbose.

       Returns { 'predictions' : { theta : DataFrame },
                 'coefficients' : { theta : DataFrame },
                 'singularValues' : { theta : DataFrame } } with each
       DataFrame the one SMap() returns. If returnObject the SMapBatch
       object is returned and DataFrames are built only when its
       ProjectionByTheta, CoefficientsByTheta or SingularValuesByTheta
       are read.'''

    S = SMapBatchClass( dataFrame       = dataFrame,
                        columns         = columns,
                        target          = target,
                        lib             = lib,
                        pred            = pred,
                        E               = E,
                        Tp              = Tp,
                        knn             = knn,
                        tau             = tau,
                        theta           = theta,
                        exclusionRadius = exclusionRadius,
                        embedded        = embedded,
                        validLib        = validLib,
                        noTime          = noTime,
                        ignoreNan       = ignoreNan,
                        verbose         = verbose,
                        warnUnderDetermined = warnUnderDetermined )

    S.Run()

    if returnObject :
        return S
    else :
        return { 'predictions'    : S.ProjectionByTheta,
                 'coefficients'   : S.CoefficientsByTheta,
                 'singularValues' : S.SingularValuesByTheta }

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def CCM(dataFrame        = None,
         columns          = "",
         target           = "",
         libSizes         = "",
         sample           = 30,
         E                = 0,
         Tp               = 0,
         knn              = 0,
         tau              = -1,
         exclusionRadius  = 0,
         seed             = None,
         embedded         = False,
         validLib         = [],
         includeData      = False,
         noTime           = False,
         mpMethod         = None,
         parallel         = True,
         sharedMB         = 0.01,
         verbose          = False,
         showPlot         = False,
         returnObject     = False,
         legacy           = False ) :
    '''Convergent Cross Mapping.

    In version 2.5.0 two implementations are supported via `legacy`:
       CCM    : New 2.5.0 implementation with shared memory & parallel
       CCM_24 : Legacy 2.4.0 implementation with FwdMap RevMap & sequential
    '''

    # Instantiate CCMClass object
    if legacy:
        # __init__ creates .FwdMap & .RevMap Simplex objects
        C = CCM_24_Class( dataFrame       = dataFrame,
                          columns         = columns,
                          target          = target,
                          E               = E,
                          Tp              = Tp,
                          knn             = knn,
                          tau             = tau,
                          exclusionRadius = exclusionRadius,
                          libSizes        = libSizes,
                          sample          = sample,
                          seed            = seed,
                          includeData     = includeData,
                          embedded        = embedded,
                          validLib        = validLib,
                          noTime          = noTime,
                          ignoreNan       = True,
                          mpMethod        = mpMethod,
                          sequential      = not bool(parallel),
                          verbose         = verbose )

        # Embedding of Forward & Reverse mapping
        C.FwdMap.EmbedData()
        C.FwdMap.RemoveNan()
        C.RevMap.EmbedData()
        C.RevMap.RemoveNan()

    else:
        C = CCMClass( dataFrame       = dataFrame,
                      columns         = columns,
                      target          = target,
                      E               = E,
                      Tp              = Tp,
                      knn             = knn,
                      tau             = tau,
                      exclusionRadius = exclusionRadius,
                      libSizes        = libSizes,
                      sample          = sample,
                      seed            = seed,
                      validLib        = validLib,
                      embedded        = embedded,
                      includeData     = includeData,
                      parallel        = parallel,
                      mpMethod        = mpMethod,
                      sharedMB        = sharedMB,
                      verbose         = verbose )

        # Explicit member calls
        C.Validate()
        C.Embed()

    C.Project()

    if showPlot :
        title = f'E = {C.E}'
        if C.libMeans.shape[1] == 3 :
            # CCM of two different variables
            ax = C.libMeans.plot(
                'LibSize', [ C.libMeans.columns[1], C.libMeans.columns[2] ],
                title = title, linewidth = 3 )
        elif C.libMeans.shape[1] == 2 :
            # CCM of degenerate columns : target
            ax = C.libMeans.plot( 'LibSize', C.libMeans.columns[1],
                                  title = title, linewidth = 3 )

        ax.set( xlabel = "Library Size", ylabel = "CCM ρ" )
        axhline( y = 0, linewidth = 1 )
        show()

    if returnObject :
        return C
    else :
        if includeData :
            if legacy:
                return { 'libMeans'      : C.libMeans,
                         'PredictStats1' : C.PredictStats1,
                         'PredictStats2' : C.PredictStats2 }
            else:
                return C.libMeans
        else :
            return C.libMeans

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def Multiview( dataFrame       = None,
               columns         = "",
               target          = "",
               lib             = "",
               pred            = "",
               D               = 0,
               E               = 1, 
               Tp              = 1,
               knn             = 0,
               tau             = -1,
               multiview       = 0,
               exclusionRadius = 0,
               trainLib        = True,
               excludeTarget   = False,
               ignoreNan       = True,
               verbose         = False,
               numProcess      = 4,
               mpMethod        = None,
               chunksize       = 1,
               kdWorkers       = -1,
               showPlot        = False,
               returnObject    = False ):
    '''Multiview prediction on path/file.'''

    # Instantiate MultiviewClass object
    # __init__ creates .Simplex_, calls Validate(), Setup()
    M = MultiviewClass( dataFrame       = dataFrame,
                        columns         = columns,
                        target          = target,
                        lib             = lib,
                        pred            = pred,
                        D               = D,
                        E               = E,
                        Tp              = Tp,
                        knn             = knn,
                        tau             = tau,
                        multiview       = multiview,
                        exclusionRadius = exclusionRadius,
                        trainLib        = trainLib,
                        excludeTarget   = excludeTarget,
                        ignoreNan       = ignoreNan,
                        verbose         = verbose,
                        numProcess      = numProcess,
                        mpMethod        = mpMethod,
                        chunksize       = chunksize,
                        kdWorkers       = kdWorkers,
                        returnObject    = returnObject )

    M.Rank()
    M.Project()

    # multiview averaged prediction
    df = concat( M.topRankProjections.values(), axis = 1 )
    df = df[ 'Predictions' ]
    multiviewPredict = df.mean( axis = 1 )

    # Get a Simplex returned DataFrame for Time and Observations
    df_pred = iter( M.topRankProjections.values() ).__next__()

    df = DataFrame( { 'Time'        : df_pred['Time'],
                      'Observations': df_pred['Observations'],
                      'Predictions' : multiviewPredict } )

    M.Projection = df

    # View DataFrame
    colCombos = list( M.topRankProjections.keys() )
    dfCombos  = DataFrame( {'Columns': colCombos } )

    topRankStats = {}
    for combo in colCombos :
        df_ = M.topRankProjections[ combo ]
        topRankStats[ combo ] = ComputeError( df_['Observations'],
                                              df_['Predictions'] )
    M.topRankStats = topRankStats
    M.View         = concat( [ dfCombos, DataFrame( M.topRankStats.values() ) ],
                             axis = 1 )

    if showPlot :
        PlotObsPred( M.Projection, "", M.D, M.Tp )

    if returnObject :
        return M
    else :
        return { 'Predictions' : M.Projection, 'View' : M.View }

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def EmbedDimension( dataFrame       = None,
                    columns         = "",
                    target          = "",
                    maxE            = 10,
                    lib             = "",
                    pred            = "",
                    Tp              = 1,
                    tau             = -1,
                    exclusionRadius = 0,
                    embedded        = False,
                    validLib        = [],
                    noTime          = False,
                    ignoreNan       = True,
                    verbose         = False,
                    numProcess      = 4,
                    mpMethod        = None,
                    chunksize       = 1,
                    kdWorkers       = -1,
                    showPlot        = True ):
    '''Estimate optimal embedding dimension [1:maxE].'''

    # Setup Pool
    Evals = [ E for E in range( 1, maxE + 1 ) ]
    args = { 'columns'         : columns,
             'target'          : target,
             'lib'             : lib,
             'pred'            : pred,
             'Tp'              : Tp,
             'tau'             : tau,
             'exclusionRadius' : exclusionRadius,
             'embedded'        : embedded,
             'validLib'        : validLib,
             'noTime'          : noTime,
             'kdWorkers'       : kdWorkers,
             'ignoreNan'       : ignoreNan }

    # Create iterable for Pool.starmap, use repeated copies of data, args
    poolArgs = zip( Evals, repeat( dataFrame ), repeat( args ) )

    # Multiargument starmap : EmbedDimSimplexFunc in PoolFunc
    mpContext = get_context( mpMethod )
    with mpContext.Pool( processes = numProcess ) as pool :
        rhoList = pool.starmap( PoolFunc.EmbedDimSimplexFunc, poolArgs,
                                chunksize = chunksize )

    df = DataFrame( {'E':Evals, 'rho':rhoList} )

    if showPlot :
        title = "Tp=" + str(Tp)
        ax = df.plot( 'E', 'rho', title = title,
                      label = f"{columns} : {target}", linewidth = 3 )
        ax.set( xlabel = "Embedding Dimension",
                ylabel = "Prediction Skill ρ" )
        ax.legend()
        show()

    return df

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def PredictInterval( dataFrame       = None,
                     columns         = "",
                     target          = "",
                     lib             = "",
                     pred            = "",
                     maxTp           = 10,
                     E               = 1,
                     tau             = -1,
                     exclusionRadius = 0,
                     embedded        = False,
                     validLib        = [],
                     noTime          = False,
                     ignoreNan       = True,
                     verbose         = False,
                     numProcess      = 4,
                     mpMethod        = None,
                     chunksize       = 1,
                     kdWorkers       = -1,
                     showPlot        = True ):
    '''Estimate optimal prediction interval [1:maxTp]'''

    # Setup Pool
    Evals = [ Tp for Tp in range( 1, maxTp + 1 ) ]
    args = { 'columns'         : columns,
             'target'          : target,
             'lib'             : lib,
             'pred'            : pred,
             'E'               : E,
             'tau'             : tau,
             'exclusionRadius' : exclusionRadius,
             'embedded'        : embedded,
             'validLib'        : validLib,
             'noTime'          : noTime,
             'kdWorkers'       : kdWorkers,
             'ignoreNan'       : ignoreNan }

    # Create iterable for Pool.starmap, use repeated copies of data, args
    poolArgs = zip( Evals, repeat( dataFrame ), repeat( args ) )

    # Multiargument starmap : EmbedDimSimplexFunc in PoolFunc
    mpContext = get_context( mpMethod )
    with mpContext.Pool( processes = numProcess ) as pool :
        rhoList = pool.starmap( PoolFunc.PredictIntervalSimplexFunc, poolArgs,
                                chunksize = chunksize )

    df = DataFrame( {'Tp':Evals, 'rho':rhoList} )

    if showPlot :
        if embedded :
            if IsIterable( columns ) :
                E = len( columns )
            else :
                E = len( columns.split() )
        title = "E=" + str( E )
        ax = df.plot( 'Tp', 'rho', title = title,
                      label = f"{columns} : {target}", linewidth = 3 )
        ax.set( xlabel = "Forecast Interval",
                ylabel = "Prediction Skill ρ" )
        ax.legend()
        show()

    return df

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def PredictExclusionRadius( dataFrame       = None,
                            columns         = "",
                            target          = "",
                            lib             = "",
                            pred            = "",
                            Tp              = 1,
                            E               = 1,
                            tau             = -1,
                            exclusionRadius = None,
                            embedded        = False,
                            validLib        = [],
                            noTime          = False,
                            ignoreNan       = True,
                            verbose         = False,
                            numProcess      = 4,
                            mpMethod        = None,
                            chunksize       = 1,
                            kdWorkers       = -1,
                            showPlot        = True ):
    '''Estimate optimal prediction against exclusion radius'''

    if exclusionRadius is None :
        exclusionRadius = [0,1,2,3,4,5,6,7,8,9,10,12,14,16,18,20,25,30]
    elif not IsIterable( exclusionRadius ) :
        exclusionRadius = [int(x) for x in exclusionRadius.split()]

    # Setup Pool
    args = { 'columns'         : columns,
             'target'          : target,
             'lib'             : lib,
             'pred'            : pred,
             'E'               : E,
             'Tp'              : Tp,
             'tau'             : tau,
             'embedded'        : embedded,
             'validLib'        : validLib,
             'noTime'          : noTime,
             'kdWorkers'       : kdWorkers,
             'ignoreNan'       : ignoreNan }

    # Create iterable for Pool.starmap, use repeated copies of data, args
    poolArgs = zip( exclusionRadius, repeat( dataFrame ), repeat( args ) )

    # Multiargument starmap : EmbedDimSimplexFunc in PoolFunc
    mpContext = get_context( mpMethod )
    with mpContext.Pool( processes = numProcess ) as pool :
        rhoList = pool.starmap( PoolFunc.PredictExclusionRadiusSimplexFunc,
                                poolArgs, chunksize = chunksize )

    df = DataFrame( {'Exclusion radius':exclusionRadius, 'rho':rhoList} )

    if showPlot :
        if embedded :
            if IsIterable( columns ) :
                E = len( columns )
            else :
                E = len( columns.split() )
        title = "E=" + str( E ) + "  Tp=" + str(Tp)
        ax = df.plot( 'Exclusion radius', 'rho', title = title,
                      label = f"{columns} : {target}", linewidth = 3 )
        ax.set( xlabel = "Exclusion radius",
                ylabel = "Prediction Skill ρ" )
        ax.legend()
        show()

    return df

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def PredictNonlinear( dataFrame       = None,
                      columns         = "",
                      target          = "",
                      theta           = None,
                      lib             = "",
                      pred            = "",
                      E               = 1,
                      Tp              = 1,
                      knn             = 0,
                      tau             = -1,
                      exclusionRadius = 0,
                      solver          = None,
                      embedded        = False,
                      validLib        = [],
                      noTime          = False,
                      ignoreNan       = True,
                      verbose         = False,
                      numProcess      = 4,
                      mpMethod        = None,
                      chunksize       = 1,
                      kdWorkers       = -1,
                      showPlot        = True,
                      batch           = False ):
    '''Estimate S-map localisation over theta.

       batch : if True all thetas are solved in one SMapBatch() call that
       shares the embedding and distances across thetas, instead of one
       SMap() per theta in a process Pool. Prediction skill matches the
       Pool path. solver must be None : SMapBatch has its own solver.
       numProcess, mpMethod, chunksize and kdWorkers do not apply and are
       ignored with a warning if set.

       A theta scan reaches large theta by design, where fewer than E+1
       neighbors carry the fit. SMap and SMapBatch warn about that when
       called alone. Here neither path warns per theta : the predictions
       with fewer than E+1 effective neighbors are counted for each theta
       and reported in one warning, only if verbose is True.'''

    if batch :
        # SMapBatch solves normal equations : it has no solver argument.
        # Raise rather than silently use a different solver than asked.
        if solver is not None :
            raise ValueError( 'PredictNonlinear(): batch = True uses the '
                              'SMapBatch solver, solver must be None.' )

        # Pool arguments mean nothing without a Pool. Warn if the user set
        # any : defaults are read from the signature, not repeated here.
        parameters = signature( PredictNonlinear ).parameters
        given      = { 'numProcess' : numProcess, 'mpMethod'  : mpMethod,
                       'chunksize'  : chunksize,  'kdWorkers' : kdWorkers }
        ignored    = [ name for name, value in given.items()
                       if value != parameters[ name ].default ]
        if ignored :
            warn( f'PredictNonlinear(): batch = True ignores {ignored}.' )

    if theta is None :
        theta = [ 0.01, 0.1, 0.3, 0.5, 0.75, 1,
                  1.5, 2, 3, 4, 5, 6, 7, 8, 9 ]
    elif isinstance( theta, str ) :
        theta = [ float( t ) for t in theta.split() ]
    elif not IsIterable( theta ) :
        theta = [ float( theta ) ]   # a single number

    # Setup Pool
    args = { 'columns'         : columns,
             'target'          : target, 
             'lib'             : lib,
             'pred'            : pred,
             'E'               : E,
             'Tp'              : Tp,
             'knn'             : knn,
             'tau'             : tau,
             'exclusionRadius' : exclusionRadius,
             'solver'          : solver,
             'embedded'        : embedded,
             'validLib'        : validLib,
             'noTime'          : noTime,
             'kdWorkers'       : kdWorkers,
             'ignoreNan'       : ignoreNan }

    # E+1 coefficients in each local linear model. With embedded data E is
    # the number of columns, as SMap sets it.
    if embedded :
        if IsIterable( columns ) :
            nDim = len( columns ) + 1
        else :
            nDim = len( columns.split() ) + 1
    else :
        nDim = E + 1

    if batch :
        rhoList, nUnderDeterminedList, nPredictionsList = \
            _PredictNonlinearBatch( dataFrame, theta, args )
    else :
        # Create iterable for Pool.starmap, use repeated copies of data, args
        poolArgs = zip( theta, repeat( dataFrame ), repeat( args ) )

        # Multiargument starmap : EmbedDimSimplexFunc in PoolFunc
        mpContext = get_context( mpMethod )
        with mpContext.Pool( processes = numProcess ) as pool :
            results = pool.starmap( PoolFunc.PredictNLSMapFunc, poolArgs,
                                    chunksize = chunksize )

        # each result : ( rho, nUnderDetermined, nPredictions )
        rhoList              = [ result[0] for result in results ]
        nUnderDeterminedList = [ result[1] for result in results ]
        nPredictionsList     = [ result[2] for result in results ]

    # Predictions with fewer than E+1 effective neighbors, per theta. Not
    # warned for each theta : reported once, and only if verbose.
    if verbose :
        message = SMapUnderDeterminedMessage( 'PredictNonlinear()', nDim,
                                              theta, nUnderDeterminedList,
                                              nPredictionsList )
        if message :
            warn( message )

    df = DataFrame( {'theta':theta, 'rho':rhoList} )

    if showPlot :
        title = "E=" + str( nDim - 1 )

        ax = df.plot( 'theta', 'rho', title = title,
                      label = f"{columns} : {target}", linewidth = 3 )
        ax.set( xlabel = "S-map Localisation (θ)",
                ylabel = "Prediction Skill ρ" )
        ax.legend()
        show()

    return df

#------------------------------------------------------------------------
#
#------------------------------------------------------------------------
def _PredictNonlinearBatch( dataFrame, theta, args ) :
    '''Prediction skill rho for each theta from one SMapBatch call.

       Reads the raw prediction arrays of the SMapBatch object, so no
       prediction or coefficient DataFrames are built. Returns
       ( rhoList, nUnderDeterminedList, nPredictionsList ) with one entry
       for every element of theta in order, as the Pool path does :
       SMapBatch needs unique thetas so repeats are solved once and looked
       up. The two counts are predictions with fewer than E+1 effective
       neighbors, and predictions made, for the caller to report.
       SMapBatch itself is told not to warn.'''

    # Pool-only arguments are dropped : SMapBatch has no solver or KDTree
    batchArgs = { name : value for name, value in args.items()
                  if name not in ( 'solver', 'kdWorkers' ) }

    uniqueTheta = list( dict.fromkeys( float( t ) for t in theta ) )

    S = SMapBatchClass( dataFrame = dataFrame, theta = uniqueTheta,
                        warnUnderDetermined = False, **batchArgs )
    S.Run()

    nUnderDetermined, nPredictions = SMapUnderDeterminedCounts(
                                         S.effectiveNeighborsTheta, S.E + 1 )

    resultByTheta = {}
    for thetaIndex, thetaValue in enumerate( S.thetaList ) :
        error = ComputeError( S.observations,
                              S.projectionTheta[ thetaIndex ] )
        resultByTheta[ thetaValue ] = ( error[ 'rho' ],
                                        int( nUnderDetermined[ thetaIndex ] ),
                                        int( nPredictions[ thetaIndex ] ) )

    results = [ resultByTheta[ float( t ) ] for t in theta ]

    return ( [ result[0] for result in results ],
             [ result[1] for result in results ],
             [ result[2] for result in results ] )
