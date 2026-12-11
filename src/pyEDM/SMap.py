# python modules

# package modules
from numpy  import apply_along_axis, insert, isnan, isfinite, exp
from numpy  import full, integer, linspace, mean, nan, power, sum, where
from pandas import DataFrame, Series, concat

from numpy.linalg import lstsq # from scipy.linalg import lstsq

##########################################################################
# Dense / batched S-Map : additional imports
from numpy        import array, einsum, empty, finfo, hstack, maximum, ones
from numpy        import partition, sqrt, take_along_axis, triu_indices 
from numpy.linalg import eigh
from scipy.spatial.distance import cdist
##########################################################################

# local modules
from .EDM import EDM as EDMClass

#-----------------------------------------------------------
class SMap( EDMClass ):
    '''SMap class : child of EDM'''

    ######################################################################
    dense           = True       # False : always use the knn / KDTree path
    denseChunkElems = 2_000_000 # (rows x lib) elements per chunk : caps memory
    storeNeighbors  = False
    ######################################################################

    def __init__( self,
                  dataFrame       = None,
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
                  verbose         = False ):
        '''Initialize SMap as child of EDM.
           Set data object to dataFrame.
           Setup : Validate(), CreateIndices(), get targetVec, time'''

        # Instantiate EDM class: inheret all members to self
        super(SMap, self).__init__( dataFrame, 'SMap' )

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

        ##################################################################
        # theta may be a scalar or a sequence : all thetas share one
        # embedding / distance / neighbor computation.
        self.thetaIsSeq = hasattr( theta, '__len__' ) and \
                          not isinstance( theta, str )
        self.thetaList  = [ float( t ) for t in theta ] \
                          if self.thetaIsSeq else None
        # { theta : DataFrame } for sequences. Single-valued members
        # (Projection, Coefficients, SingularValues) hold the first theta.
        self.ProjectionByTheta     = {}
        self.CoefficientsByTheta   = {}
        self.SingularValuesByTheta = {}
        ##################################################################

        self.exclusionRadius = exclusionRadius
        self.solver          = solver
        self.embedded        = embedded
        self.validLib        = validLib
        self.noTime          = noTime
        self.kdWorkers       = kdWorkers
        self.generateSteps   = generateSteps
        self.generateConcat  = generateConcat
        self.ignoreNan       = ignoreNan
        self.verbose         = verbose

        # SMap storage
        self.Coefficients   = None # DataFrame SMap API output
        self.SingularValues = None # DataFrame SMap API output
        self.coefficients   = None # ndarray SMap output (N_pred, E+1)
        self.singularValues = None # ndarray SMap output (N_pred, E+1)

        # Setup
        self.Validate()      # EDM Method: set knn default, E if embedded
        self.CreateIndices() # Generate lib_i & pred_i, validLib

        self.targetVec = self.Data[ [ self.target[0] ] ].to_numpy()

        if self.noTime :
            # Generate a time/index vector, store as ndarray
            timeIndex = [ i for i in range( 1, self.Data.shape[0] + 1 ) ]
            self.time = Series( timeIndex, dtype = int ).to_numpy()
        else :
            # 1st data column is time
            self.time = self.Data.iloc[ :, 0 ].to_numpy()

        if self.solver is None :
            self.solver = lstsq

    #-------------------------------------------------------------------
    # Methods
    #-------------------------------------------------------------------
    def Run( self ) :
    #-------------------------------------------------------------------
        self.EmbedData()
        self.RemoveNan()

        ##################################################################
        # Dense path : default knn (all library) with the default lstsq
        # solver. Skips KDTree & per-row loop; handles theta sequences.
        if self.DenseEligible() :
            self.ProjectDense()
            return
        ##################################################################

        self.FindNeighbors()

        ##################################################################
        # theta sequence on the knn path : neighbors found once
        if self.thetaIsSeq :
            self.ProjectThetaSeq()
            return
        ##################################################################

        self.Project()
        self.FormatProjection()

    #-------------------------------------------------------------------
    def Project( self ) :
    #-------------------------------------------------------------------
        '''For each prediction row compute projection as the linear
           combination of regression coefficients (C) of weighted
           embedding vectors (A) against target vector (B) : AC = B.

           Weights reflect the SMap theta localization of the knn
           for each prediction. Default knn = len( lib_i ). 

           Matrix A has (weighted) constant (1) first column
           to enable a linear intercept/bias term.

           Sugihara (1994) doi.org/10.1098/rsta.1994.0106
        '''

        if self.verbose:
            print( f'{self.name}: Project()' )

        N_pred = len( self.pred_i )
        N_dim  = self.E + 1

        self.projection     = full( N_pred, nan, dtype = float )
        self.variance       = full( N_pred, nan, dtype = float )
        self.coefficients   = full( (N_pred, N_dim), nan, dtype = float )
        self.singularValues = full( (N_pred, N_dim), nan, dtype = float )

        embedding = self.Embedding.to_numpy() # reference to ndarray

        # Average distance per prediction row over FINITE (valid)
        # neighbors only : nan padding slots are excluded. Rows with no
        # finite neighbor yield nan, which flags an empty (skipped) row.
        finite      = isfinite( self.knn_distances )
        finite_cnt  = finite.sum( axis = 1 )
        dist_sum    = where( finite, self.knn_distances, 0. ).sum( axis = 1 )
        distRowMean = full( N_pred, nan, dtype = float )
        nz          = finite_cnt > 0
        # Mean neighbor distance of each prediction row : valid neighbors only
        distRowMean[ nz ] = dist_sum[ nz ] / finite_cnt[ nz ]

        # Weight matrix of row vectors
        if self.theta == 0 :
            W = full( self.knn_distances.shape, 1., dtype = float )
        else :
            distRowScale = self.theta / distRowMean
            W = exp( -distRowScale[:,None] * self.knn_distances )

        # knn_neighbors + Tp
        knn_neighbors_Tp = self.knn_neighbors + self.Tp # N_pred x knn

        # Function to select targetVec for rows of Boundary condition matrix
        def GetTargetRow( knn_neighbor_row ) :
            return self.targetVec[ knn_neighbor_row ][:,0]

        # Boundary condition matrix of knn + Tp targets : N_pred x knn
        B = apply_along_axis( GetTargetRow, 1, knn_neighbors_Tp )

        if self.targetVecNan :
            # If there are nan in the targetVec need to remove them
            # from B since Solver returns nan. B_valid is matrix of
            # B row booleans of valid data for pred rows
            # Function to apply isfinite to rows
            def FiniteRow( B_row ) :
                return isfinite( B_row )

            B_valid = apply_along_axis( FiniteRow, 1, B )

        # Weighted boundary condition matrix of targets : N_pred x knn
        wB = W * B

        # Process each prediction row
        for row in range( N_pred ) :

            # Empty row : no finite-distance neighbors survived exclusion /
            # validLib. Leave projection, coefficients, variance at their
            # nan defaults rather than fabricating from excluded neighbors.
            if isnan( distRowMean[ row ] ) :
                continue

            # Valid slots : finite distance (exclude nan padding) and
            # when the target has nan finite target value. Using the
            # finiteness mask (not the weight) makes padding inert
            # independently of theta so theta == 0 needs no special case.
            valid_i = isfinite( self.knn_distances[ row, : ] )
            if self.targetVecNan :
                valid_i = valid_i & B_valid[ row, : ]

            if not valid_i.any() :
                # Finite neighbors exist but all have nan targets : nan row
                continue

            # Allocate array : shape (knn, N_dim) preserved
            A = full( ( self.knn, N_dim ), nan, dtype = float )

            A[:,0] = W[row,:] # Intercept bias terms in column 0 (weighted)

            libRows = self.knn_neighbors[ row, : ] # 1 x knn

            for j in range( 1, N_dim ) :
                A[ :, j ] = W[ row, : ] * embedding[ libRows, j-1 ]

            # Restrict A, wB_ to valid slots (drop nan padding & nan targets)
            A   = A [ valid_i, : ]
            wB_ = wB[ row, valid_i ]

            # Linear mapping of theta weighted embedding A onto weighted target B
            C, SV = self.Solver( A, wB_ )

            # Length-safe assignment : an under-determined fit (fewer valid
            # neighbors than N_dim) returns SV shorter than N_dim.
            self.coefficients[ row, :len( C ) ] = C
            if SV is not None :
                self.singularValues[ row, :len( SV ) ] = SV

            # Prediction is local linear projection.
            if isnan( C[0] ) :
                projection_ = 0
            else :
                projection_ = C[0]

            for e in range( 1, N_dim ) :
                projection_ = projection_ + \
                    C[e] * embedding[ self.pred_i[ row ], e-1 ]

            self.projection[ row ] = projection_

            # "Variance" estimate assuming weights are probabilities.
            # Restricted to valid slots for all theta (padding excluded).
            Wv       = W[ row, valid_i ]
            deltaSqr = power( B[ row, valid_i ] - projection_, 2 )
            self.variance[ row ] = sum( Wv * deltaSqr ) / sum( Wv )
    
     #-------------------------------------------------------------------
    def ProjectThetaSeq( self ) :
    #-------------------------------------------------------------------
        '''knn path with a theta sequence : FindNeighbors() has run once,
           Project() is repeated for each theta.'''
        thetaSeq = self.theta
        P, C, S  = {}, {}, {}
        for th in self.thetaList :
            self.theta = th
            self.Project()
            self.FormatProjection()
            P[th], C[th], S[th] = \
                self.Projection, self.Coefficients, self.SingularValues
        self.theta = thetaSeq
        self._StoreByTheta( P, C, S )

    #-------------------------------------------------------------------
    def _StoreByTheta( self, P, C, S ) :
    #-------------------------------------------------------------------
        self.ProjectionByTheta     = P
        self.CoefficientsByTheta   = C
        self.SingularValuesByTheta = S
        first = self.thetaList[0]
        self.Projection, self.Coefficients, self.SingularValues = \
            P[first], C[first], S[first]

    #-------------------------------------------------------------------
    def DenseEligible( self ) :
    #-------------------------------------------------------------------
        '''Dense path applies whenever dense=True and using the default lstsq solver.'''
        return bool( self.dense and self.solver is lstsq )

    #-------------------------------------------------------------------
    def ProjectDense( self ) :
    #-------------------------------------------------------------------
        '''S-Map without KDTree and without a per-row loop.

           For each chunk of prediction rows : distances to all library
           rows (cdist), exclusion / knn masks, then for EVERY theta the
           weighted normal equations ( A^T W^2 A ) C = A^T W^2 b for all
           rows with one matrix multiply, solved by a batched symmetric
           eigendecomposition. Chunk-outer / theta-inner : distances are
           computed once per chunk and never stored for all rows, so peak
           memory is ~denseChunkElems regardless of library size.

           Same neighbor rules as FindNeighbors() : exclusionRadius, self
           match on libOverlap, validLib, keep the knn nearest.
           
           Rows where cond(G) >= 1 / sqrt(eps) automatically fall back to
           lstsq on A_p = W_p Z to avoid cond(A)^2 precision loss at large
           theta.
        '''
        if self.verbose:
            print( f'{self.name}: ProjectDense()' )

        #------------------------------------------------------------
        # Filter library by validLib - same rules as FindNeighbors()
        #------------------------------------------------------------
        if len( self.validLib ) :
            # Convert self.validLib boolean vector to data indices
            data_i     = array( range( self.Data.shape[0] ), dtype = int )
            validLib_i = data_i[ self.validLib ]

            # Filter lib_i to only include valid library points
            lib_i_valid = array( [ i for i in self.lib_i if i in validLib_i ],
                                dtype = int )

            if len( lib_i_valid ) == 0 :
                raise ValueError(
                    f'{self.name}: FindNeighbors() : '
                    'No valid library points found. '
                    'All library points excluded by validLib.' )
            
            if len( lib_i_valid ) < self.knn :
                # Invalid embedding/library specification.
                # The valid library (after validLib / nan removal) has fewer than
                # knn points: knn nearest neighbors do not exist for any prediction.
                raise ValueError(
                    f'{self.name}: FindNeighbors() : valid library size '
                    f'{len(lib_i_valid)} is less than knn={self.knn}. '
                    'Reduce knn to at most the valid library size, or widen '
                    'validLib / check the library for nan.' )

            # Replace lib_ with lib_i_valid
            self.lib_i = lib_i_valid

        # Dimensions
        N_lib    = len( self.lib_i )
        N_pred   = len( self.pred_i )
        N_dim    = self.E + 1
        knn      = min( self.knn, N_lib )  # knn = minimum of self.knn and N_lib
        thetas   = self.thetaList if self.thetaIsSeq else [ float(self.theta) ]
        N_theta  = len( thetas )

        #------------------------------------------------------------------------------------
        # Precompute library-only products for normal equations (A^T A) C = A^T B,
        # equivalently (Z^T W^2 Z) C = Z^T W^2 y or G C = H, once for all rows & thetas.
        # 
        # y  (N_lib,)                   : unweighted target vector
        # Z  (N_lib, N_dim)             : unweighted augmented design matrix
        # ZZ (N_lib, N_dim*(N_dim+1)/2) : pairwise products between library vectors z_l z_l^T
        # Zy (N_lib, N_dim)             : library vectors z_l scaled by the target values y_l
        #------------------------------------------------------------------------------------

        yl = self.targetVec[ self.lib_i + self.Tp, 0 ]   # yl = library set target(t+Tp) values

        if self.targetVecNan :
            yfin   = isfinite( yl )
            yclean = where( yfin, yl, 0. )               # yl, with non-finite replaced by 0
        else :
            yfin   = ones( N_lib, dtype = bool )
            yclean = yl   # preserves NaN in Zy if targetVec has NaN and ignoreNan=False

        embedding = self.Embedding.to_numpy()

        # Add finite data check to match FindNeighbors() behavior
        if not self.ignoreNan :
            if not ( isfinite( embedding[ self.lib_i ] ).all() and
                    isfinite( embedding[ self.pred_i ] ).all() ) :
                raise ValueError(
                    f'{self.name}: ProjectDense() : '
                    'data must be finite, check for nan or inf values.' )

        Z  = hstack( [ ones( ( N_lib, 1 ) ), embedding[ self.lib_i ] ] )
        iu = triu_indices( N_dim )  # z_l z_l^T is symmetric; we only need to store upper triangular entries
        ZZ = ( Z[:,:,None] * Z[:,None,:] )[ :, iu[0], iu[1] ]
        Zy = Z * yclean[ :, None ]

        # Empty vectors for projections, variances, coefficients, and singular values
        projection     = full( ( N_theta, N_pred ),        nan, dtype = float )
        variance       = full( ( N_theta, N_pred ),        nan, dtype = float )
        coefficients   = full( ( N_theta, N_pred, N_dim ), nan, dtype = float )
        singularValues = full( ( N_theta, N_pred, N_dim ), nan, dtype = float )

        # Step size for processing chunks of predictions
        chunkSize = max( 1, int( self.denseChunkElems // max( N_lib , 1 ) ) )

        # Empty matrices for storing neighbors if storeNeighbors == True
        if self.storeNeighbors :
            self.knn_neighbors = full( ( N_pred, knn ), self.lib_i[0], dtype = int )
            self.knn_distances = full( ( N_pred, knn ), nan, dtype = float )

        # -------------------------------------------------------------------------
        # Solve normal equations (A^T A) C = A^T B for a chunk of prediction points
        # -------------------------------------------------------------------------
        for s0 in range( 0, N_pred, chunkSize ) :

            # Compute the distance matrix D (chunkSize, N_lib) for a chunk of prediction points using cdist
            predChunk = slice( s0, s0 + chunkSize )
            D  = cdist( embedding[ self.pred_i ][ predChunk ], embedding[ self.lib_i ] )

            # Apply temporal exclusion radius: set D to nan where |pred - lib| <= exclusionRadius
            if self.exclusionRadius > 0 :
                D[ abs( self.pred_i[ predChunk , None ] - self.lib_i[ None, : ] ) <= self.exclusionRadius ] = nan
            
            # Exclude self-match if libOverlap == True
            elif self.libOverlap :
                D[ self.pred_i[ predChunk , None ] == self.lib_i[ None, : ] ] = nan

            Dfin = isfinite( D )

            # Store neighbors if specified
            if self.storeNeighbors :
                order   = D.argsort( axis = 1, kind = 'stable' )[ :, :knn ]
                d_sort  = take_along_axis( D, order, axis = 1 )
                idx_row = self.lib_i[ order ]

                has_valid = isfinite( d_sort[ :, :1 ] )
                fill_idx  = where( has_valid, idx_row[ :, :1 ], self.lib_i[0] )
                idx_row   = where( isfinite( d_sort ), idx_row, fill_idx )

                self.knn_distances[ predChunk , : ] = d_sort
                self.knn_neighbors[ predChunk , : ] = idx_row

            # Apply knn selection: set D to nan for neighbors beyond knn
            if ( Dfin.sum( axis = 1 ) > knn ).any() :
                # keep the knn nearest (ties at the knn-th distance are kept)
                kth = partition( D, knn - 1, axis = 1 )[ :, knn-1 : knn ]
                D[ D > kth ] = nan
                Dfin = isfinite( D )

            dMean       = D.sum( axis = 1, where = Dfin ) / maximum( Dfin.sum( axis = 1 ), 1 )
            dMean       = where( dMean > 0, dMean, 1. )
            validPairs  = Dfin & yfin[ None, : ]    # Valid (pred, lib) pairs: finite distance and finite target
            validCount  = validPairs.sum( axis = 1) # Number of valid library vectors per prediction point
            hasValid    = validCount > 0            # Whether each prediction has >= 1 valid library vector
            nChunk      = D.shape[0]                # Number of predictions in this chunk (<= chunkSize)

            # ---------------------------------------------------------------
            # Solve normal equations for this prediction chunk for each theta
            # ---------------------------------------------------------------
            for t, th in enumerate( thetas ) :
                if th == 0 :
                    W = validPairs.astype( float )
                else :
                    # Compute S-map weights W = e^ (-theta * d / dMean ) for valid entries
                    W = where( validPairs, exp( -( th / dMean )[:, None] * D ), 0. )
                w2 = W * W       # squared S-map weights (square each element of W)

                # Build normal-equation terms G = Z^T W^2 Z and h = Z^T W^2 y for each prediction
                g = w2 @ ZZ
                G = empty( ( nChunk, N_dim, N_dim ) )
                G[ :, iu[0], iu[1] ] = g
                G[ :, iu[1], iu[0] ] = g
                h = w2 @ Zy

                # Solve G[p]c[p] = h[p] for all prediction rows p in the chunk at once
                C, SV, ill_cond = self._SolveBatchedEigh( G, h, validCount )

                # Fallback: re-solve ill-conditioned rows directly via lstsq 
                # to avoid cond(A)^2 precision loss at large theta
                if ill_cond.any() :
                    bad = where( ill_cond )[0]
                    for p in bad :
                        vp = validPairs[ p ]
                        Ap = W[ p, vp ][ :, None ] * Z[ vp ]
                        Bp = W[ p, vp ] * yclean[ vp ]
                        Cp, _, _, svp = lstsq( Ap, Bp, rcond = None )
                        C[ p ] = Cp
                        SV[ p, :len( svp ) ] = svp
                        SV[ p, len( svp ): ] = 0.

                # Evaluate the local linear model for every prediction point in the chunk to get predictions p
                p = C[:,0] + einsum( 'pk,pk->p', C[:,1:], embedding[ self.pred_i ][ predChunk ] )

                # Evaluate the prediction variance v
                wSum = W.sum( axis = 1 )
                dSqr = where( validPairs, power( yclean[None,:] - p[:,None], 2 ), 0. )
                v = ( W * dSqr ).sum( axis = 1 ) / where( wSum > 0, wSum, 1. )

                # Mask invalid projections
                p[ ~hasValid ]  = nan
                v[ ~hasValid ]  = nan
                C[ ~hasValid ]  = nan
                SV[ ~hasValid ] = nan

                projection[ t, predChunk ] = p
                variance[ t, predChunk ] = v
                coefficients[ t, predChunk ] = C
                singularValues[ t, predChunk ] = SV

        P, Cd, Sd = {}, {}, {}
        for t, th in enumerate( thetas ) :
            self.projection     = projection[t]
            self.variance       = variance[t]
            self.coefficients   = coefficients[t]
            self.singularValues = singularValues[t]
            self.FormatProjection()
            P[th], Cd[th], Sd[th] = \
                self.Projection, self.Coefficients, self.SingularValues

        if self.thetaIsSeq :
            self._StoreByTheta( P, Cd, Sd )
            self.projection, self.variance = projection[0], variance[0]
            self.coefficients, self.singularValues = coefficients[0], singularValues[0]

    #-------------------------------------------------------------------
    @staticmethod
    def _SolveBatchedEigh( G, h, validCount ) :
    #-------------------------------------------------------------------
        '''Batched solve of G c = h (G = A^T A) by eigendecomposition.
           Flags rows where cond(G) >= 1 / sqrt(eps) so ProjectDense()
           falls back to lstsq on A_p = W_p Z before cond(A)^2 precision
           loss occurs.'''
        N_dim = G.shape[2]
        eps   = finfo( float ).eps

        # eigenvalues contains the squared singular values of A in ascending order
        eigenvals, eigenvecs = eigh( G )

        smaxSq = maximum( eigenvals[ :, -1: ], 0. )
        scale  = maximum( validCount, N_dim )[:, None]

        # Fall back when cond(G) >= 1 / sqrt(eps)
        condCut  = sqrt( eps ) * smaxSq
        ill_cond = ( validCount > 0 ) & (
            ( eigenvals[ :, 0 ] <= condCut[ :, 0 ] ) | ( smaxSq[ :, 0 ] <= finfo( float ).tiny )
        )

        cutSq = ( ( eps * scale ) ** 2 ) * smaxSq
        valid = ( eigenvals > cutSq ) & ( ~ill_cond[ :, None ] )
        inv   = where( valid, 1. / where( eigenvals > 0., eigenvals, 1. ), 0. )

        C  = einsum( 'pjk,pk->pj', eigenvecs, inv * einsum( 'pkj,pk->pj', eigenvecs, h ) )
        SV = sqrt( maximum( eigenvals[ :, ::-1 ], 0. ) )

        return C, SV, ill_cond

    #-------------------------------------------------------------------
    def Solver( self, A, wB ) :
    #-------------------------------------------------------------------
        '''Call SMap solver. Default is numpy.lstsq'''

        if self.solver.__class__.__name__ in \
           [ 'function', '_ArrayFunctionDispatcher' ] and \
           self.solver.__name__ == 'lstsq' :
            # numpy default lstsq or scipy lstsq
            C, residuals, rank, SV = self.solver( A, wB, rcond = None )
            return C, SV

        # Otherwise, sklearn.linear_model passed as solver
        # Coefficient matrix A has weighted unity vector in the first
        # column to create a bias (intercept) term. sklearn.linear_model's
        # include an intercept term by default. Ignore first column of A.
        LM = self.solver.fit( A[:,1:], wB )
        C  = LM.coef_
        if hasattr( LM, 'intercept_' ) :
            C = insert( C, 0, LM.intercept_ ) 
        else :
            C = insert( C, 0, nan ) # Insert nan for intercept term

        if self.solver.__class__.__name__ == 'LinearRegression' :
            SV = LM.singular_ # Only LinearRegression has singular_
            SV = insert( SV, 0, nan )
        else :
            SV = None # full( A.shape[0], nan )

        return C, SV

    #-------------------------------------------------------------------
    def Generate( self ) :
    #-------------------------------------------------------------------
        '''SMap Generation
           Given lib: override pred to be single prediction at end of lib
           Replace self.Projection with G.Projection

           Note: Generation with datetime time values fails: incompatible
                 numpy.datetime64, timedelta64 and python datetime, timedelta
        '''
        if self.verbose:
            print( f'{self.name}: Generate()' )

        ##################################################################
        if self.thetaIsSeq :
            raise ValueError( f'{self.name} Generate(): theta must be a ' +
                              'scalar, not a sequence.' )
        ##################################################################

        # Local references for convenience
        N      = self.Data.shape[0]
        column = self.columns[0]
        target = self.target[0]
        lib    = self.lib

        # Override pred for single prediction at end of lib
        pred = [ lib[-1] - 1, lib[-1] ]
        if self.verbose:
            print(f'{self.name}: Generate(): pred overriden to {pred}')

        # Output DataFrames to replace self.Projection, self.Coefficients...
        if self.noTime :
            time_dtype = float # numpy int cannot represent nan, use float
        else :
            self.ConvertTime()

            time0 = self.time[0]
            if isinstance( time0, int ) or isinstance( time0, integer ) :
                time_dtype = float # numpy int cannot represent nan, use float
            else :
                time_dtype = type( time0 )

        nOutRows  = self.generateSteps
        generated = DataFrame({'Time' : full(nOutRows, nan, dtype = time_dtype),
                               'Observations'  : full(nOutRows, nan),
                               'Predictions'   : full(nOutRows, nan),
                               'Pred_Variance' : full(nOutRows, nan)})

        coeff_ = full( (nOutRows, self.E + 2), nan )
        if self.tau < 0 :
            coefNames = [f'∂{target}/∂{target}(t-{e})' for e in range(self.E)]
        else :
            coefNames = [f'∂{target}/∂{target}(t+{e})' for e in range(self.E)]
        colNames = [ 'Time', 'C0' ] + coefNames
        genCoeff = DataFrame( coeff_, columns = colNames )

        sv_      = full( (nOutRows, self.E + 2), nan )
        colNames = [ 'Time' ] + [ f'C{i}' for i in range( self.E + 1 ) ]
        genSV    = DataFrame( sv_, columns = colNames )

        # Allocate vector for univariate column data
        # At each iteration the prediction is stored in columnData
        # timeData and columnData are copied to newData for next iteration
        columnData     = full( N + nOutRows, nan )
        columnData[:N] = self.Data.loc[ :, column ] # First col only

        # Allocate output time vector & newData DataFrame
        timeData = full( N + nOutRows, nan )
        if self.noTime :
            # If noTime create a time vector and join into self.Data
            timeData[:N] = linspace( 1, N, N )
            timeDF       = DataFrame( {'Time' : timeData[:N]} )
            self.Data    = timeDF.join( self.Data, lsuffix = '_' )
        else :
            timeData[:N] = self.time # Presume column 0 is time

        newData = self.Data.copy()

        #-------------------------------------------------------------------
        # Loop for each feedback generation step
        #-------------------------------------------------------------------
        for step in range( self.generateSteps ) :
            if self.verbose :
                print( f'{self.name}: Generate(): step {step} {"="*50}')

            # Local SMapClass for generation
            G = SMap( dataFrame       = newData,
                      columns         = column,
                      target          = target,
                      lib             = lib,
                      pred            = pred,
                      E               = self.E,
                      Tp              = self.Tp,
                      knn             = self.knn,
                      tau             = self.tau,
                      theta           = self.theta,
                      exclusionRadius = self.exclusionRadius,
                      solver          = self.solver,
                      embedded        = self.embedded,
                      validLib        = self.validLib,
                      noTime          = self.noTime,
                      generateSteps   = self.generateSteps,
                      generateConcat  = self.generateConcat,
                      ignoreNan       = self.ignoreNan,
                      verbose         = self.verbose )

            # 1) Generate prediction ----------------------------------
            G.Run()

            if self.verbose :
                print( 'G.Projection' )
                print( G.Projection ); print()

            newPrediction = G.Projection['Predictions'].iat[-1]
            newTime       = G.Projection.iloc[-1, 0] # Presume col 0 is time

            # 2) Save prediction in generated --------------------------
            generated.iloc[ step, : ] = G.Projection.iloc    [-1, :]
            genCoeff.iloc [ step, : ] = G.Coefficients.iloc  [-1, :]
            genSV.iloc    [ step, : ] = G.SingularValues.iloc[-1, :]

            if self.verbose :
                print( f'2) generated\n{generated}\n' )

            # 3) Increment library by adding another row index ---------
            # Dynamic library not implemented

            # 4) Increment prediction indices --------------------------
            pred = [ p + 1 for p in pred ]

            if self.verbose:
                print(f'4) pred {pred}')

            # 5) Add 1-step ahead projection to newData for next Project()
            columnData[ N + step ] = newPrediction
            timeData  [ N + step ] = newTime

            # JP : for big data this is likely not efficient
            newData = DataFrame( { 'Time'      : timeData  [:(N + step + 1)],
                                   f'{column}' : columnData[:(N + step + 1)] } )

            if self.verbose:
                print(f'5) newData: {newData.shape}  newData.tail(4):')
                print( newData.tail(4) )
        #^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        # Loop for each feedback generation step
        #----------------------------------------------------------

        # Replace self.Projection with generated
        if self.generateConcat :
            timeName = self.Data.columns[0]
            dataDF   = self.Data.loc[ :, [timeName, column] ]
            dataDF.columns = [ 'Time', 'Observations' ]
            self.Projection = concat( [ dataDF, generated ], axis = 0 )
        else :
            self.Projection = generated

        self.Coefficients   = genCoeff
        self.SingularValues = genSV
