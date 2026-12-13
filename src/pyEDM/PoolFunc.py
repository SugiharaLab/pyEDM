
# Local modules
import pyEDM.API as API
from .AuxFunc import ComputeError, SMapUnderDeterminedCounts

#------------------------------------------------------
# Function to evaluate multiview predictions top combos
#------------------------------------------------------
def MultiviewSimplexPred( combo, data, args ) :

    df = API.Simplex( dataFrame       = data,
                      columns         = list( combo ),
                      target          = args['target'], 
                      lib             = args['lib'],
                      pred            = args['pred'],
                      E               = args['E'], 
                      Tp              = args['Tp'],
                      tau             = args['tau'],
                      exclusionRadius = args['exclusionRadius'],
                      embedded        = args['embedded'],
                      noTime          = args['noTime'],
                      kdWorkers       = args['kdWorkers'],
                      ignoreNan       = args['ignoreNan'] )
    return df

#----------------------------------------------------
# Function to evaluate combo rank (rho)
#----------------------------------------------------
def MultiviewSimplexRho( combo, data, args ) :

    df = API.Simplex( dataFrame       = data,
                      columns         = list( combo ),
                      target          = args['target'], 
                      lib             = args['lib'],
                      pred            = args['pred'],
                      E               = args['E'], 
                      Tp              = args['Tp'],
                      tau             = args['tau'],
                      exclusionRadius = args['exclusionRadius'],
                      embedded        = args['embedded'],
                      noTime          = args['noTime'],
                      ignoreNan       = args['ignoreNan'] )

    err = ComputeError( df['Observations'], df['Predictions'] )
    return err['rho']

#----------------------------------------------------
# Function to evaluate Simplex in EmbedDimension Pool
#----------------------------------------------------
def EmbedDimSimplexFunc( E, data, args ) :

    df = API.Simplex( dataFrame       = data,
                      columns         = args['columns'],
                      target          = args['target'], 
                      lib             = args['lib'],
                      pred            = args['pred'],
                      E               = E, 
                      Tp              = args['Tp'],
                      tau             = args['tau'],
                      exclusionRadius = args['exclusionRadius'],
                      embedded        = args['embedded'],
                      validLib        = args['validLib'],
                      noTime          = args['noTime'],
                      kdWorkers       = args['kdWorkers'],
                      ignoreNan       = args['ignoreNan'] )

    err = ComputeError( df['Observations'], df['Predictions'] )
    return err['rho']

#-----------------------------------------------------
# Function to evaluate Simplex in PredictInterval Pool
#-----------------------------------------------------
def PredictIntervalSimplexFunc( Tp, data, args ) :

    df = API.Simplex( dataFrame       = data,
                      columns         = args['columns'],
                      target          = args['target'], 
                      lib             = args['lib'],
                      pred            = args['pred'],
                      E               = args['E'], 
                      Tp              = Tp,
                      tau             = args['tau'],
                      exclusionRadius = args['exclusionRadius'],
                      embedded        = args['embedded'],
                      validLib        = args['validLib'],
                      noTime          = args['noTime'],
                      kdWorkers       = args['kdWorkers'],
                      ignoreNan       = args['ignoreNan'] )

    err = ComputeError( df['Observations'], df['Predictions'] )
    return err['rho']

#------------------------------------------------------------
# Function to evaluate Simplex in PredictExclusionRadius Pool
#------------------------------------------------------------
def PredictExclusionRadiusSimplexFunc( exclusionRadius, data, args ) :

    df = API.Simplex( dataFrame       = data,
                      columns         = args['columns'],
                      target          = args['target'], 
                      lib             = args['lib'],
                      pred            = args['pred'],
                      E               = args['E'], 
                      Tp              = args['Tp'],
                      tau             = args['tau'],
                      exclusionRadius = exclusionRadius,
                      embedded        = args['embedded'],
                      validLib        = args['validLib'],
                      noTime          = args['noTime'],
                      kdWorkers       = args['kdWorkers'],
                      ignoreNan       = args['ignoreNan'] )

    err = ComputeError( df['Observations'], df['Predictions'] )
    return err['rho']

#-----------------------------------------------------
# Function to evaluate SMap in PredictNonlinear Pool
#-----------------------------------------------------
def PredictNLSMapFunc( theta, data, args ) :

    S = API.SMap( dataFrame       = data,
                  columns         = args['columns'],
                  target          = args['target'], 
                  lib             = args['lib'],
                  pred            = args['pred'],
                  E               = args['E'], 
                  Tp              = args['Tp'],
                  knn             = args['knn'],
                  tau             = args['tau'],
                  theta           = theta,
                  exclusionRadius = args['exclusionRadius'],
                  solver          = args['solver'],
                  embedded        = args['embedded'],
                  validLib        = args['validLib'],
                  noTime          = args['noTime'],
                  kdWorkers       = args['kdWorkers'],
                  ignoreNan       = args['ignoreNan'],
                  returnObject    = True,
                  warnUnderDetermined = False )

    df  = S.Projection
    err = ComputeError( df['Observations'], df['Predictions'] )

    # Predictions with fewer than E+1 effective neighbors : counted here and
    # reported once by PredictNonlinear(), not warned from each worker.
    nUnderDetermined, nPredictions = SMapUnderDeterminedCounts(
                                         S.effectiveNeighbors, S.E + 1 )

    return err['rho'], int( nUnderDetermined ), int( nPredictions )
