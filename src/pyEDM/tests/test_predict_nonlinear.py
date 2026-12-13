"""
test_predict_nonlinear.py — EDM.PredictNonlinear tests.
"""

# Python distribution modules
import warnings

# Community modules
import pytest
from numpy import allclose

# Local modules
import pyEDM as EDM
from conftest import PredictNonlinearArgs, ValidData, GetMP_ContextName


def test_predict_nonlinear_tentmap():
    '''PredictNonlinear on TentMapNoise'''
    data = EDM.sampleData['TentMapNoise']
    kwargs = PredictNonlinearArgs.copy()
    kwargs.update( dict( columns    = 'TentMap',
                         target     = 'TentMap',
                         lib        = [1, 500],
                         pred       = [501, 800],
                         E          = 4,
                         Tp         = 1,
                         tau        = -1,
                         numProcess = 10,
                         theta      = [0.01, 0.1, 0.3, 0.5, 0.75, 1, 1.5,
                                       2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20],
                         mpMethod   = GetMP_ContextName() ) )  # Remove > 3.13
    df  = EDM.PredictNonlinear( data, **kwargs )
    dfv = round( ValidData( 'PredictNonlinear_valid.csv' ), 6 )

    assert dfv.equals( round( df, 6 ) )


# Same problem as test_predict_nonlinear_tentmap(), solved with batch = True
BatchTheta  = [ 0.01, 0.1, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9,
                10, 15, 20 ]
BatchKwargs = dict( columns = 'TentMap', target = 'TentMap', lib = [1, 500],
                    pred = [501, 800], E = 4, Tp = 1, tau = -1,
                    showPlot = False, batch = True )


def test_predict_nonlinear_batch_matches_validation():
    '''batch = True reproduces the Pool path validation values, in theta
       order, with the same columns. The aggregated under-determined
       warning at the largest thetas is expected.'''
    data = EDM.sampleData['TentMapNoise']
    with warnings.catch_warnings():
        warnings.simplefilter( 'ignore' )
        df = EDM.PredictNonlinear( data, theta = BatchTheta, **BatchKwargs )
    dfv = ValidData( 'PredictNonlinear_valid.csv' )

    assert list( df.columns ) == list( dfv.columns )
    assert allclose( df['theta'], dfv['theta'] )
    # rho is rounded to 6 digits : allow a last-digit flip
    assert allclose( df['rho'], dfv['rho'], rtol = 0, atol = 2e-6 )


def test_predict_nonlinear_batch_repeated_theta():
    '''One row per theta given, in order, repeats included, as the Pool
       path returns. SMapBatch needs unique thetas so repeats are looked up.'''
    data = EDM.sampleData['TentMapNoise']
    df   = EDM.PredictNonlinear( data, theta = [ 2, 0.5, 2 ],
                                 **BatchKwargs )

    assert df['theta'].tolist() == [ 2, 0.5, 2 ]
    assert df['rho'][0] == df['rho'][2]
    assert df['rho'][0] != df['rho'][1]


def _UnderDeterminedWarnings( data, **kwargs ):
    '''PredictNonlinear over a theta scan that reaches large theta : the
       effective-neighbor warnings raised in this process.'''
    with warnings.catch_warnings( record = True ) as caught:
        warnings.simplefilter( 'always' )
        EDM.PredictNonlinear( data, theta = BatchTheta, **kwargs )
    return [ w for w in caught if 'effective neighbors' in str( w.message ) ]


def test_predict_nonlinear_under_determined_warning( capfd ):
    '''A theta scan reaches the under-determined range by design. Neither
       path warns for each theta : silent unless verbose is True, then one
       warning from PredictNonlinear itself. capfd sees the worker
       processes of the Pool path, which pytest.warns cannot.'''
    data = EDM.sampleData['TentMapNoise']

    for kwargs in ( dict( BatchKwargs ),
                    dict( BatchKwargs, batch = False, numProcess = 2,
                          mpMethod = GetMP_ContextName() ) ):
        capfd.readouterr()                       # discard earlier output

        assert _UnderDeterminedWarnings( data, **kwargs ) == []
        assert 'effective neighbors' not in capfd.readouterr().err

        found = _UnderDeterminedWarnings( data, verbose = True, **kwargs )
        assert len( found ) == 1
        assert 'PredictNonlinear()' in str( found[0].message )
        assert 'effective neighbors' not in capfd.readouterr().err


def test_predict_nonlinear_batch_arguments():
    '''solver must be None with batch. Pool-only arguments that were set
       are ignored with a warning, and defaults are not reported.'''
    data   = EDM.sampleData['TentMapNoise']
    kwargs = dict( BatchKwargs, theta = [ 1, 2 ] )

    with pytest.raises( ValueError, match = 'solver must be None' ):
        EDM.PredictNonlinear( data, solver = EDM.SMap, **kwargs )

    with pytest.warns( UserWarning, match = r"ignores \['numProcess'\]" ):
        EDM.PredictNonlinear( data, numProcess = 2, **kwargs )

    with warnings.catch_warnings():
        warnings.simplefilter( 'error' )   # any warning fails the test
        EDM.PredictNonlinear( data, **kwargs )
