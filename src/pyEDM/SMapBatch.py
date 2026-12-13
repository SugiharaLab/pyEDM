'''SMapBatch : batched S-Map prediction.

   S-Map fits a local linear model A C = B for every prediction row, with
   A = W Z and B = W y the weighted augmented embedding and target. SMap
   builds A per row from KDTree neighbors and calls a solver in a Python
   loop. SMapBatch instead solves the weighted normal equations

       G C = h,   G = Z^T W^2 Z,   h = Z^T W^2 y

   where G is (E+1) x (E+1) whatever the library size, so G and h for a
   whole chunk of prediction rows come from two matrix multiplies against
   library-only products, and one batched eigendecomposition solves every
   row at once. No KDTree, no per-row loop.

   Notation of issue #76 : normalMatrix is G, normalRhs is h, design is Z,
   weights is W, coefs is C, singVals are the singular values of A.

   Forming G squares cond(A); rows with cond(G) above 1/sqrt(eps) are
   re-solved by lstsq on A, the method SMap uses, and are flagged in
   illPosed.
'''

# Python distribution modules
from warnings import warn

# Community modules
from numpy  import einsum, empty, exp, finfo, full, hstack, isfinite, nan
from numpy  import maximum, ones, partition, power, sqrt, triu_indices, where
from numpy  import zeros
from numpy.linalg           import eigh, lstsq
from pandas                 import Series
from scipy.spatial.distance import cdist

# Local modules
from .AuxFunc import FilterValidLib, ExclusionMask
from .AuxFunc import SMapEffectiveNeighbors, SMapUnderDeterminedCounts
from .AuxFunc import SMapUnderDeterminedMessage
from .EDM     import EDM as EDMClass

#-------------------------------------------------------------------
class SMapBatch( EDMClass ):
    '''SMapBatch class : child of EDM.

       EDM, CreateIndices(), RemoveNan() and FormatProjection() select
       S-Map behavior with self.name == 'SMap' : knn default, nan target
       flag, coefficient and singular value output. SMapBatch needs
       exactly that behavior so it initializes EDM with the name 'SMap'
       and labels its own messages 'SMapBatch' via self.label.

       theta is a number or a sequence of numbers. A sequence is solved in
       one pass : the embedding, distances and neighbor masks are shared,
       and only the weights and the solve are repeated for each theta.

       Results are held as ndarrays with a leading theta axis, one entry
       per theta, in the order given : projectionTheta, varianceTheta,
       coefficientsTheta, singularValuesTheta and illPosedTheta. DataFrames
       are built only when ProjectionByTheta, CoefficientsByTheta or
       SingularValuesByTheta is read.

       effectiveNeighborsTheta is (sum w)^2 / sum w^2 for each prediction,
       the number of neighbors that carry the fit. Below E+1 the local
       linear model has more coefficients than effective data points : it
       is under-determined, whatever the solver reports. This is a
       modeling diagnostic and is separate from illPosedTheta, which marks
       rows where the numerical fallback solved the fit.

       nan targets follow SMap. With ignoreNan a library row with a nan
       target is dropped from every fit. Without it SMap lets the nan into
       the fit : a prediction with such a row among its neighbors has nan
       projection, variance and coefficients, and its singular values,
       which do not depend on the target, are still reported.
    '''

    # Settings
    chunkElems = 2_000_000          # (rows x lib) elements per chunk : memory

    # Forming G squares cond(A); rows with cond(G) above 1/condCut, that is
    # 1/sqrt(eps), are re-solved by lstsq on A
    condCut    = sqrt( finfo( float ).eps )

    #-------------------------------------------------------------------
    def __init__( self,
                  dataFrame       = None,
                  columns         = '',
                  target          = '',
                  lib             = '',
                  pred            = '',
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
                  warnUnderDetermined = True ):
        '''Initialize SMapBatch as child of EDM.
           Setup : Validate(), CreateIndices(), get targetVec, time'''

        # EDM behavior is keyed on name == 'SMap', see class docstring
        super( SMapBatch, self ).__init__( dataFrame, 'SMap' )
        self.label = 'SMapBatch'

        # Assign parameters from API arguments
        self.columns         = columns
        self.target          = target
        self.lib             = lib
        self.pred            = pred
        self.E               = E
        self.Tp              = Tp
        self.knn             = knn
        self.tau             = tau
        self.theta           = theta
        self.exclusionRadius = exclusionRadius
        self.embedded        = embedded
        self.validLib        = validLib
        self.noTime          = noTime
        self.ignoreNan       = ignoreNan
        self.verbose         = verbose

        # Warn once per call if predictions have fewer than E+1 effective
        # neighbors. False for a caller that reports it itself, e.g.
        # PredictNonlinear() over a theta scan. effectiveNeighborsTheta is
        # computed either way.
        self.warnUnderDetermined = warnUnderDetermined

        # EDM.Validate() reads generateSteps. Generation steps one
        # prediction at a time so batching gives it nothing : not supported.
        self.generateSteps   = 0

        # Raw results, leading axis theta. Set by Run()
        self.thetaList           = None # validated theta values, see below
        self.projectionTheta     = None # (N_theta, N_pred)
        self.varianceTheta       = None # (N_theta, N_pred)
        self.coefficientsTheta   = None # (N_theta, N_pred, E+1)
        self.singularValuesTheta = None # (N_theta, N_pred, E+1)
        self.illPosedTheta       = None # (N_theta, N_pred) bool
        self.effectiveNeighborsTheta = None # (N_theta, N_pred)
        self.observations        = None # (N_pred,) target at pred_i + Tp

        # DataFrames per theta : built on demand, not by Run(). Each is None
        # until one of the properties ProjectionByTheta, CoefficientsByTheta
        # or SingularValuesByTheta is first read, then a dict keyed by theta
        # ( the values of thetaList ) with one DataFrame per theta, in the
        # form SMap returns. _FormatAll() fills all three together.
        self._projectionByTheta     = None   # { theta : Projection }
        self._coefficientsByTheta   = None   # { theta : Coefficients }
        self._singularValuesByTheta = None   # { theta : SingularValues }

        # Setup
        self.Validate()      # EDM Method: set E if embedded, require theta
        self.CreateIndices() # Generate lib_i & pred_i, validLib

        # After Validate() so a missing theta reports as SMap does
        self.thetaList = self._ThetaList( theta )

        self.targetVec = self.Data[ [ self.target[0] ] ].to_numpy()

        if self.noTime :
            # Generate a time/index vector, store as ndarray
            timeIndex = [ i for i in range( 1, self.Data.shape[0] + 1 ) ]
            self.time = Series( timeIndex, dtype = int ).to_numpy()
        else :
            # 1st data column is time
            self.time = self.Data.iloc[ :, 0 ].to_numpy()

    #-------------------------------------------------------------------
    # Methods
    #-------------------------------------------------------------------
    def Run( self ) :
    #-------------------------------------------------------------------
        self.EmbedData()
        self.RemoveNan()
        self.ProjectBatch()

    #-------------------------------------------------------------------
    def _ThetaList( self, theta ) :
    #-------------------------------------------------------------------
        '''theta, a number or a sequence of numbers, as a list of floats.
           All thetas share one embedding and one set of distances. Each
           theta keys its result, so they must be finite and unique.'''
        if isinstance( theta, str ) :
            raise ValueError( f'{self.label}: theta must be a number or a '
                              f'sequence of numbers, not "{theta}".' )

        if hasattr( theta, '__len__' ) :
            values = list( theta )
        else :
            values = [ theta ]

        if not values :
            raise ValueError( f'{self.label}: theta sequence is empty.' )

        try :
            thetaList = [ float( value ) for value in values ]
        except ( TypeError, ValueError ) :
            raise ValueError( f'{self.label}: theta must be a number or a '
                              'sequence of numbers.' ) from None

        if not isfinite( thetaList ).all() :
            raise ValueError( f'{self.label}: theta must be finite.' )

        if len( set( thetaList ) ) != len( thetaList ) :
            raise ValueError( f'{self.label}: theta values must be unique, '
                              'each one keys its result.' )

        return thetaList

    #-------------------------------------------------------------------
    def ProjectBatch( self ) :
    #-------------------------------------------------------------------
        '''S-Map without KDTree and without a per-row loop.

           For each chunk of prediction rows : distances to all library
           rows (cdist), exclusion and knn masks, then for each theta
           the weighted normal equations for all rows of the chunk at
           once. Chunk-outer / theta-inner : distances are computed once
           per chunk and never held for all rows, so peak memory is about
           chunkElems regardless of library size.

           Neighbor rules follow FindNeighbors() : exclusionRadius, self
           match on libOverlap, validLib, keep the knn nearest. Exact ties
           at the knn-th distance are broken by lowest library row; SMap
           takes whichever tied neighbor its KDTree returns, so the two can
           differ in such rows.
        '''
        if self.verbose :
            print( f'{self.label}: ProjectBatch()' )

        # Same validLib rule as FindNeighbors() : library of valid rows
        if len( self.validLib ) :
            self.lib_i = FilterValidLib( self.lib_i, self.validLib,
                                         self.Data.shape[0], self.knn,
                                         f'{self.label}: ProjectBatch()' )

        nLib       = len( self.lib_i )
        nPred      = len( self.pred_i )
        nDim       = self.E + 1
        thetaList  = self.thetaList
        nTheta     = len( thetaList )

        # lib_i is already trimmed by embedding shift, Tp and nan removal
        # so the library can be smaller than the lib span the user gave.
        if self.knn < 1 :
            raise ValueError( f'{self.label}: ProjectBatch() : knn = '
                              f'{self.knn} leaves no neighbors, library '
                              f'size is {nLib}.' )

        if self.knn > nLib :
            raise ValueError( f'{self.label}: ProjectBatch() : '
                              f'knn={self.knn} exceeds the library size '
                              f'{nLib} after embedding shift, Tp, validLib '
                              'and nan removal. Reduce knn.' )

        # Observed target aligned with each prediction : target(pred + Tp)
        self.observations = self._Observations()

        # Result arrays, nan until a row is solved
        projection     = full( ( nTheta, nPred ),       nan )
        variance       = full( ( nTheta, nPred ),       nan )
        coefficients   = full( ( nTheta, nPred, nDim ), nan )
        singularValues = full( ( nTheta, nPred, nDim ), nan )
        illPosed       = full( ( nTheta, nPred ),       False )
        effectiveNeighbors = full( ( nTheta, nPred ),   nan )

        nNanTargetRows = nFewerRows = nNoNeighborRows = 0
        if nPred :
            nNanTargetRows, nFewerRows, nNoNeighborRows = self._SolveChunks(
                thetaList, nLib, nPred, nDim, projection, variance,
                coefficients, singularValues, illPosed, effectiveNeighbors )

        # Same condition FindNeighbors() warns about, once per call
        if nFewerRows :
            noNeighbors = ''
            if nNoNeighborRows :
                noNeighbors = ( f' {nNoNeighborRows} have no valid '
                                'neighbors and are nan.' )
            warn( f'{self.label}: ProjectBatch() : Fewer than knn='
                  f'{self.knn} neighbors outside exclusionRadius '
                  f'{self.exclusionRadius} for {nFewerRows} of {nPred} '
                  'predictions; those rows use fewer neighbors.'
                  f'{noNeighbors} Consider reducing knn or '
                  'exclusionRadius.' )

        # One warning per call : SMap is silent about these rows
        if nNanTargetRows :
            warn( f'{self.label}: ProjectBatch() : {nNanTargetRows} of '
                  f'{nPred} predictions are nan : a neighbor has a nan '
                  'target and ignoreNan is False.' )

        self._WarnUnderDetermined( effectiveNeighbors, nDim )

        self.projectionTheta     = projection
        self.varianceTheta       = variance
        self.coefficientsTheta   = coefficients
        self.singularValuesTheta = singularValues
        self.illPosedTheta       = illPosed
        self.effectiveNeighborsTheta = effectiveNeighbors

        # a new solve makes any DataFrames built earlier stale
        self._projectionByTheta     = None
        self._coefficientsByTheta   = None
        self._singularValuesByTheta = None

    #-------------------------------------------------------------------
    def _SolveChunks( self, thetaList, nLib, nPred, nDim, projection,
                      variance, coefficients, singularValues,
                      illPosed, effectiveNeighbors ) :
    #-------------------------------------------------------------------
        '''Fill projection, variance, coefficients, singularValues,
           illPosed and effectiveNeighbors in place, chunk by chunk.
           Returns ( nNanTargetRows, nFewerRows, nNoNeighborRows ) : the
           predictions made nan by a nan-target neighbor, those with fewer
           than knn neighbors left after exclusion, and those with none.'''

        knn       = self.knn
        embedding = self.Embedding.to_numpy()
        embLib    = embedding[ self.lib_i ]
        embPred   = embedding[ self.pred_i ]  # once : not per chunk

        # A nan or inf embedding has no defined distance. With ignoreNan
        # RemoveNan() already dropped such rows, otherwise stop here as
        # the KDTree in SMap would.
        if not self.ignoreNan :
            if not ( isfinite( embLib ).all() and isfinite( embPred ).all() ):
                raise ValueError( f'{self.label}: ProjectBatch() : '
                                  'data must be finite, check for nan or '
                                  'inf values.' )

        # Library targets at lib + Tp. A nan target is replaced by 0 so the
        # matrix products stay finite : the 0 is only ever multiplied by a
        # zero weight (h is built from neighbors with a target, and a row
        # with a nan-target neighbor is made nan), so it enters no sum and
        # no reported value.
        libTarget    = self.targetVec[ self.lib_i + self.Tp, 0 ]
        targetFinite = isfinite( libTarget )
        targetFilled = where( targetFinite, libTarget, 0. )

        # Library rows that enter G. With ignoreNan a nan-target row is
        # dropped everywhere. Without it SMap keeps the row in A, so it
        # stays in G, and the predictions it affects are made nan below.
        if self.ignoreNan :
            enterG = targetFinite
        else :
            enterG = ones( nLib, dtype = bool )

        #------------------------------------------------------------
        # Library-only products, computed once for all rows and thetas
        # design       (nLib, nDim)           : [ 1, embedding ] unweighted
        # designPairs  (nLib, nDim(nDim+1)/2) : upper triangle of z z^T
        # designTarget (nLib, nDim)           : z scaled by filled target
        #------------------------------------------------------------
        design       = hstack( [ ones( ( nLib, 1 ) ), embLib ] )
        upper        = triu_indices( nDim )  # z z^T is symmetric : half
        designPairs  = ( design[ :, :, None ] *
                         design[ :, None, : ] )[ :, upper[0], upper[1] ]
        designTarget = design * targetFilled[ :, None ]

        chunkSize      = max( 1, int( self.chunkElems // max( nLib, 1 ) ) )
        nNanTargetRows = nFewerRows = nNoNeighborRows = 0

        for start in range( 0, nPred, chunkSize ) :
            rows = slice( start, start + chunkSize )

            # Distances (chunk, nLib), excluded pairs -> nan
            distances = cdist( embPred[ rows ], embLib )
            distances[ ExclusionMask( self.pred_i[ rows ], self.lib_i,
                                      self.exclusionRadius,
                                      self.libOverlap ) ] = nan

            # Keep exactly the knn nearest, as SMap does. partition puts
            # nan last, so a row with fewer than knn finite distances has
            # kthDistance = nan and nothing is cut.
            if ( isfinite( distances ).sum( axis = 1 ) > knn ).any() :
                kthDistance = partition( distances, knn - 1,
                                         axis = 1 )[ :, knn - 1 : knn ]
                distances[ distances > kthDistance ] = nan

                # Exact ties at the knn-th distance (common in symmetric
                # or discretized data) leave more than knn neighbors. Keep
                # only as many tied rows as are needed, lowest library row
                # first, so the neighbor count and choice are deterministic.
                tiedAtKth  = distances == kthDistance
                tiedToKeep = knn - ( distances < kthDistance ).sum(
                                       axis = 1, keepdims = True )
                distances[ tiedAtKth &
                           ( tiedAtKth.cumsum( axis = 1 ) >
                             tiedToKeep ) ] = nan

            distanceFinite = isfinite( distances )
            meanDistance   = distances.sum( axis = 1,
                                            where = distanceFinite ) / \
                             maximum( distanceFinite.sum( axis = 1 ), 1 )
            meanDistance   = where( meanDistance > 0, meanDistance, 1. )
            neighborInG    = distanceFinite & enterG[ None, : ]
            hasNeighbor    = neighborInG.any( axis = 1 )

            # Predictions left with fewer than knn neighbors by exclusion
            neighborCount    = distanceFinite.sum( axis = 1 )
            nFewerRows      += int( ( neighborCount < knn ).sum() )
            nNoNeighborRows += int( ( neighborCount == 0 ).sum() )

            # Predictions with a nan-target neighbor : nan unless ignoreNan
            if self.ignoreNan :
                hasNanTargetNeighbor = zeros( len( neighborInG ), dtype = bool )
            else :
                hasNanTargetNeighbor = ( distanceFinite &
                                         ~targetFinite[ None, : ]
                                       ).any( axis = 1 )
            nNanTargetRows += int( hasNanTargetNeighbor.sum() )

            # Rows left nan : nothing to fit, or a nan target in the fit
            noPrediction = ~hasNeighbor | hasNanTargetNeighbor

            for thetaIndex, thetaValue in enumerate( thetaList ) :
                # S-Map weights W = exp( -theta d / meanDistance ), 0 where
                # the pair is not a neighbor in G
                if thetaValue == 0 :
                    weights = neighborInG.astype( float )
                else :
                    weights = where( neighborInG,
                                     exp( -( thetaValue /
                                             meanDistance )[ :, None ] *
                                          distances ), 0. )
                weightsSqr = weights * weights
                weightSum  = weights.sum( axis = 1 )

                # G (symmetric : fill both triangles) from all neighbors,
                # h from neighbors with a target. They differ only for
                # rows already made nan, h there is not reported.
                half = weightsSqr @ designPairs
                normalMatrix = empty( ( distances.shape[0], nDim, nDim ) )
                normalMatrix[ :, upper[0], upper[1] ] = half
                normalMatrix[ :, upper[1], upper[0] ] = half
                if self.ignoreNan :
                    rhsWeights = weightsSqr   # nan targets already weight 0
                else :
                    rhsWeights = where( targetFinite[ None, : ],
                                        weightsSqr, 0. )
                normalRhs = rhsWeights @ designTarget

                coefs, singVals, illConditioned = self._SolveNormalEq(
                    normalMatrix, normalRhs, hasNeighbor )

                # Forming G squares cond(A) : rows with cond(G) above
                # 1/sqrt(eps) are re-solved by lstsq on A, as SMap does
                for row in where( illConditioned )[ 0 ] :
                    rowPairs = neighborInG[ row ]
                    rowCoefs, _, _, rowSingVals = lstsq(
                        weights[ row, rowPairs ][ :, None ] *
                            design[ rowPairs ],
                        weights[ row, rowPairs ] * targetFilled[ rowPairs ],
                        rcond = None )
                    coefs[ row ]    = rowCoefs
                    singVals[ row ] = nan   # under-determined : fewer than
                    singVals[ row, :len( rowSingVals ) ] = rowSingVals # nDim

                # Local linear model evaluated at each prediction vector
                prediction = coefs[ :, 0 ] + einsum(
                                 'pk,pk->p', coefs[ :, 1: ], embPred[ rows ] )

                # "Variance" assuming weights are probabilities
                squaredDiff = where( neighborInG,
                                     power( targetFilled[ None, : ] -
                                            prediction[ :, None ], 2 ), 0. )
                predVariance = ( weights * squaredDiff ).sum( axis = 1 ) / \
                               where( weightSum > 0, weightSum, 1. )

                # Rows with nothing to fit have nan everywhere. Rows with
                # a nan-target neighbor lose projection, variance and
                # coefficients : singular values do not depend on target.
                # Effective number of neighbors (sum w)^2 / sum w^2 : how
                # many neighbors carry this fit, see class docstring
                effective = SMapEffectiveNeighbors( weights )
                effective[ noPrediction ] = nan

                prediction  [ noPrediction ]  = nan
                predVariance[ noPrediction ]  = nan
                coefs       [ noPrediction ]  = nan
                singVals    [ ~hasNeighbor ]  = nan

                projection    [ thetaIndex, rows ] = prediction
                variance      [ thetaIndex, rows ] = predVariance
                coefficients  [ thetaIndex, rows ] = coefs
                singularValues[ thetaIndex, rows ] = singVals
                illPosed      [ thetaIndex, rows ] = illConditioned
                effectiveNeighbors[ thetaIndex, rows ] = effective

        return nNanTargetRows, nFewerRows, nNoNeighborRows

    #-------------------------------------------------------------------
    def _WarnUnderDetermined( self, effectiveNeighbors, nDim ) :
    #-------------------------------------------------------------------
        '''One warning per call if some predictions have fewer than E+1
           effective neighbors : the local linear model has more
           coefficients than data points carrying it. nan entries, the
           predictions not made, are not counted. Not issued if
           warnUnderDetermined is False.'''
        if not self.warnUnderDetermined :
            return

        nUnderDetermined, nPredictions = SMapUnderDeterminedCounts(
                                             effectiveNeighbors, nDim )
        message = SMapUnderDeterminedMessage(
                      f'{self.label}: ProjectBatch()', nDim,
                      self.thetaList, nUnderDetermined, nPredictions )
        if message :
            warn( message )

    #-------------------------------------------------------------------
    def _SolveNormalEq( self, normalMatrix, normalRhs, hasNeighbor ) :
    #-------------------------------------------------------------------
        '''Batched solve of G c = h by symmetric eigendecomposition.

           Returns ( coefs, singVals, illConditioned ). The eigenvalues of
           G are the squared singular values of A, so singVals is their
           square root, descending.

           Forming G squares cond(A); rows with cond(G) above 1/sqrt(eps)
           are re-solved by lstsq on A. illConditioned flags those rows,
           cond(G) >= 1 / condCut. The solve here is skipped for them (zero
           inverse eigenvalues), the caller overwrites those rows.'''
        eigenvalues, eigenvectors = eigh( normalMatrix )   # ascending
        largest = eigenvalues[ :, -1 ]

        illConditioned = hasNeighbor & (
            ( eigenvalues[ :, 0 ] <= self.condCut * largest ) |
            ( largest <= finfo( float ).tiny ) )

        # Eigenvalues of well-posed rows are all > condCut * largest > 0
        inverse = where( illConditioned[ :, None ], 0.,
                         1. / where( eigenvalues > 0., eigenvalues, 1. ) )

        coefs    = einsum( 'pjk,pk->pj', eigenvectors, inverse *
                           einsum( 'pkj,pk->pj', eigenvectors, normalRhs ) )
        singVals = sqrt( maximum( eigenvalues[ :, ::-1 ], 0. ) )

        return coefs, singVals, illConditioned

    #-------------------------------------------------------------------
    def _Observations( self ) :
    #-------------------------------------------------------------------
        '''Target value at pred_i + Tp, nan where that is beyond the data.
           This is the Observations column FormatProjection() aligns with
           each prediction.'''
        obsIndex = self.pred_i + self.Tp
        inRange  = ( obsIndex >= 0 ) & ( obsIndex < self.targetVec.shape[0] )
        obs      = full( len( self.pred_i ), nan )
        obs[ inRange ] = self.targetVec[ obsIndex[ inRange ], 0 ]
        return obs

    #-------------------------------------------------------------------
    def _FormatAll( self ) :
    #-------------------------------------------------------------------
        '''Build the per-theta DataFrames once, on first use. Each is the
           DataFrame SMap makes : FormatProjection() does the formatting
           from the single-theta arrays it reads, so they are set here for
           each theta in turn. All three dicts are built together.'''
        if self._projectionByTheta is not None :
            return                       # already built

        if self.projectionTheta is None :
            raise RuntimeError( f'{self.label}: Run() has not been called.' )

        projections, coefficients, singularValues = {}, {}, {}
        for thetaIndex, thetaValue in enumerate( self.thetaList ) :
            self.projection     = self.projectionTheta    [ thetaIndex ]
            self.variance       = self.varianceTheta      [ thetaIndex ]
            self.coefficients   = self.coefficientsTheta  [ thetaIndex ]
            self.singularValues = self.singularValuesTheta[ thetaIndex ]
            self.FormatProjection()
            projections   [ thetaValue ] = self.Projection
            coefficients  [ thetaValue ] = self.Coefficients
            singularValues[ thetaValue ] = self.SingularValues

        self._projectionByTheta     = projections
        self._coefficientsByTheta   = coefficients
        self._singularValuesByTheta = singularValues

    #-------------------------------------------------------------------
    @property
    def ProjectionByTheta( self ) :
    #-------------------------------------------------------------------
        '''{ theta : Projection DataFrame }, keys are thetaList, built on
           first read'''
        self._FormatAll()
        return self._projectionByTheta

    #-------------------------------------------------------------------
    @property
    def CoefficientsByTheta( self ) :
    #-------------------------------------------------------------------
        '''{ theta : Coefficients DataFrame }, keys are thetaList, built
           on first read'''
        self._FormatAll()
        return self._coefficientsByTheta

    #-------------------------------------------------------------------
    @property
    def SingularValuesByTheta( self ) :
    #-------------------------------------------------------------------
        '''{ theta : SingularValues DataFrame }, keys are thetaList,
           built on first read'''
        self._FormatAll()
        return self._singularValuesByTheta
