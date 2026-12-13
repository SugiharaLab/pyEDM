"""
test_smap_batch.py — EDM.SMapBatch tests : parity with EDM.SMap and
the AuxFunc helpers FilterValidLib() and ExclusionMask().

Parity contract : one fixed tolerance for every theta and library.
Rows SMapBatch flags illPosed ( the lstsq fallback fired ) are not held
to it : their fit is too sensitive for two correct lstsq calls on the same
A, with rows in a different order, to agree to it.
"""

# Python distribution modules
import warnings

# Community modules
import pytest
from numpy import array, diff, isnan, nan, allclose
from pandas.testing import assert_frame_equal

# Local modules
import pyEDM as EDM
from pyEDM.AuxFunc import FilterValidLib, ExclusionMask
# The class : pyEDM.SMapBatch is the API function of the same name
from pyEDM.SMapBatch import SMapBatch as SMapBatchClass

# Large-theta cases are under-determined and warn by design. The warning
# itself is tested below with warnings.catch_warnings.
pytestmark = pytest.mark.filterwarnings( 'ignore:.*effective neighbors' )

# Fixed agreement tolerance : relative and absolute
RTOL = 1e-6
ATOL = 1e-6

circle = EDM.sampleData[ 'circle' ]
block  = EDM.sampleData[ 'block_3sp' ]

# validLib : every third row excluded
everyThird = [ i % 3 != 0 for i in range( circle.shape[0] ) ]

# circle with nan in the data : nan embedding row and nan target
circleNan = circle.copy()
circleNan.loc[ 50, 'x' ] = nan

# circle with nan in the target column y only, the embedding of x is finite
circleNanTarget = circle.copy()
circleNanTarget.loc[ 60, 'y' ] = nan

univar = dict( columns = 'x', target = 'x', E = 2 )
multi  = dict( columns = 'x_t y_t z_t', target = 'x_t', E = 3,
               lib = [ 1, 100 ], pred = [ 101, 190 ], embedded = True )

# name : ( data, SMap / SMapBatch keyword arguments )
Cases = {
    'plain'     : ( circle, dict( lib = [ 1, 100 ], pred = [ 101, 198 ],
                                  theta = 2., **univar ) ),
    'overlap'   : ( circle, dict( lib = [ 1, 100 ], pred = [ 1, 100 ],
                                  theta = 2., knn = 20, **univar ) ),
    'xrad'      : ( circle, dict( lib = [ 1, 150 ], pred = [ 1, 150 ],
                                  theta = 1., knn = 30, exclusionRadius = 5,
                                  **univar ) ),
    'validLib'  : ( circle, dict( lib = [ 1, 150 ], pred = [ 151, 198 ],
                                  theta = 1., knn = 10,
                                  validLib = everyThird, **univar ) ),
    'Tpneg'     : ( circle, dict( lib = [ 1, 100 ], pred = [ 101, 198 ],
                                  Tp = -2, tau = -3, theta = 2.,
                                  **univar ) ),
    'disjoint'  : ( circle, dict( lib = [ 1, 50, 100, 150 ],
                                  pred = [ 60, 90 ], theta = 2.,
                                  **univar ) ),
    'nan'       : ( circleNan, dict( lib = [ 1, 100 ], pred = [ 1, 100 ],
                                     theta = 2., **univar ) ),
    'multivar'  : ( block, dict( theta = 3., **multi ) ),
    'theta200'  : ( block, dict( theta = 200., **multi ) ),
}

# Thetas spanning uniform weights, mild and strong localization. The last
# is ill-posed for a 100 point library : its flagged rows are not asserted.
ThetaSeq = [ 0., 0.1, 1., 3., 10., 50. ]


#-------------------------------------------------------------------
def _NoTheta( name ) :
    '''Data and keyword arguments of a case, without theta.'''
    data, kwargs = Cases[ name ]
    kwargs = dict( kwargs )
    kwargs.pop( 'theta' )
    return data, kwargs


#-------------------------------------------------------------------
def _AssertParity( batch, smap, thetaIndex = 0 ) :
    '''Raw projection, variance, coefficients, singular values of batch
       at thetaIndex agree with smap within the fixed tolerance, except on
       illPosed rows. The nan pattern must match on every row.'''
    illPosed = batch.illPosedTheta[ thetaIndex ]

    pairs = [ ( batch.projectionTheta    [ thetaIndex ], smap.projection ),
              ( batch.varianceTheta      [ thetaIndex ], smap.variance ),
              ( batch.coefficientsTheta  [ thetaIndex ], smap.coefficients ),
              ( batch.singularValuesTheta[ thetaIndex ],
                smap.singularValues ) ]

    for fromBatch, fromSMap in pairs :
        assert ( isnan( fromBatch ) == isnan( fromSMap ) ).all()
        assert allclose( fromBatch[ ~illPosed ], fromSMap[ ~illPosed ],
                         rtol = RTOL, atol = ATOL, equal_nan = True )


#-------------------------------------------------------------------
def _Run( name ) :
    '''SMapBatch and SMap objects for a case, both run.'''
    data, kwargs = Cases[ name ]
    batch = EDM.SMapBatch( data, returnObject = True, **kwargs )
    smap  = EDM.SMap     ( data, returnObject = True, **kwargs )
    return batch, smap


#-------------------------------------------------------------------
def _EffectiveWarnings( function, *args, **kwargs ) :
    '''Run function, return the effective-neighbor warnings it raised.'''
    with warnings.catch_warnings( record = True ) as caught :
        warnings.simplefilter( 'always' )
        function( *args, **kwargs )
    return [ w for w in caught if 'effective neighbors' in str( w.message ) ]


#-------------------------------------------------------------------
# Parity with SMap : each case exercises a different neighbor rule
#-------------------------------------------------------------------
#   plain     disjoint lib / pred, default knn
#   overlap   self-match exclusion
#   validLib  validLib filter
#   Tpneg     negative Tp with tau -3 : library trimmed by embedding shift
#   disjoint  library in two segments
#   nan       nan in the data : rows removed from lib and pred
#   multivar  embedded multivariate
@pytest.mark.parametrize( 'name', [ 'plain', 'overlap', 'validLib', 'Tpneg',
                                    'disjoint', 'nan', 'multivar' ] )
def test_smap_batch_parity( name ) :
    '''SMapBatch agrees with SMap within the fixed tolerance.'''
    batch, smap = _Run( name )
    _AssertParity( batch, smap )


#-------------------------------------------------------------------
def test_smap_batch_ties_at_knn_distance() :
    '''Circle data is symmetric : exact distance ties at the knn-th
       neighbor. Keeping exactly knn neighbors, lowest library row first,
       reproduces SMap. theta 0 weights every neighbor equally, so the
       choice among tied neighbors shows directly in the prediction. Also
       covers exclusionRadius with overlap and knn below the library.'''
    kwargs = dict( Cases[ 'xrad' ][ 1 ], theta = 0. )
    batch  = EDM.SMapBatch( circle, returnObject = True, **kwargs )
    smap   = EDM.SMap     ( circle, returnObject = True, **kwargs )

    _AssertParity( batch, smap )


#-------------------------------------------------------------------
def test_smap_batch_large_theta_flagged() :
    '''At large theta the fits are ill-posed : the fallback fires, and any
       row disagreeing with SMap beyond tolerance is one it flagged.'''
    batch, smap = _Run( 'theta200' )
    illPosed    = batch.illPosedTheta[ 0 ]

    assert illPosed.any()

    for row in range( len( illPosed ) ) :
        agree = allclose( batch.projectionTheta[ 0 ][ row ],
                          smap.projection[ row ], rtol = RTOL, atol = ATOL,
                          equal_nan = True )
        assert agree or illPosed[ row ]


#-------------------------------------------------------------------
# theta sequence
#-------------------------------------------------------------------
def test_smap_batch_theta_sequence_matches_smap() :
    '''Each theta of a sequence agrees with SMap run at that theta.'''
    data, kwargs = _NoTheta( 'multivar' )
    batch = EDM.SMapBatch( data, theta = ThetaSeq, returnObject = True,
                           **kwargs )

    assert batch.thetaList == ThetaSeq
    assert batch.projectionTheta.shape[ 0 ] == len( ThetaSeq )

    for thetaIndex, theta in enumerate( ThetaSeq ) :
        smap = EDM.SMap( data, theta = theta, returnObject = True, **kwargs )
        _AssertParity( batch, smap, thetaIndex )


#-------------------------------------------------------------------
def test_smap_batch_theta_sequence_equals_scalar_runs() :
    '''A theta in a sequence gives exactly what SMapBatch gives for that
       theta alone : sharing the distances changes nothing.'''
    data, kwargs = _NoTheta( 'multivar' )
    sequence = EDM.SMapBatch( data, theta = ThetaSeq, returnObject = True,
                              **kwargs )

    for thetaIndex, theta in enumerate( ThetaSeq ) :
        alone = EDM.SMapBatch( data, theta = theta, returnObject = True,
                               **kwargs )
        for attribute in ( 'projectionTheta', 'varianceTheta',
                           'coefficientsTheta', 'singularValuesTheta',
                           'illPosedTheta' ) :
            assert allclose( getattr( sequence, attribute )[ thetaIndex ],
                             getattr( alone, attribute )[ 0 ],
                             rtol = 0, atol = 0, equal_nan = True )


#-------------------------------------------------------------------
def test_smap_batch_chunking_changes_nothing( monkeypatch ) :
    '''One row per chunk gives the results of one chunk to the fixed
       tolerance. Chunk shape changes the summation order inside the matrix
       products, so bit equality is not expected, and the rounding grows
       with the condition number at large theta. The xrad case exercises
       the exclusion mask on each chunk slice.'''
    data, kwargs = _NoTheta( 'xrad' )
    whole = EDM.SMapBatch( data, theta = ThetaSeq, returnObject = True,
                           **kwargs )

    monkeypatch.setattr( SMapBatchClass, 'chunkElems', 1 )
    chunked = EDM.SMapBatch( data, theta = ThetaSeq, returnObject = True,
                             **kwargs )

    for attribute in ( 'projectionTheta', 'varianceTheta',
                       'coefficientsTheta', 'singularValuesTheta',
                       'illPosedTheta' ) :
        assert allclose( getattr( whole, attribute ),
                         getattr( chunked, attribute ),
                         rtol = RTOL, atol = ATOL, equal_nan = True )


#-------------------------------------------------------------------
def test_smap_batch_results_and_dataframes() :
    '''API result is keyed by theta in the order given, for lists, tuples
       and arrays, each DataFrame the one SMap makes. The object holds raw
       arrays and builds DataFrames only when asked.'''
    data, kwargs = _NoTheta( 'plain' )
    thetas = ( 0.5, 2., 4. )

    for sequence in ( thetas, array( thetas ), list( thetas ) ) :
        result = EDM.SMapBatch( data, theta = sequence, **kwargs )
        assert set( result ) == { 'predictions', 'coefficients',
                                  'singularValues' }
        for key in result :
            assert list( result[ key ] ) == list( thetas )

    for theta in thetas :
        fromSMap = EDM.SMap( data, theta = theta, **kwargs )
        for key in result :
            assert_frame_equal( result[ key ][ theta ], fromSMap[ key ],
                                check_exact = False, rtol = RTOL,
                                atol = ATOL )

    # Object : raw arrays first, DataFrames on first access
    batch = EDM.SMapBatch( data, theta = thetas, returnObject = True,
                           **kwargs )
    assert batch.projectionTheta.shape == ( 3, len( batch.pred_i ) )
    assert batch._projectionByTheta is None and batch.Projection is None
    projection = batch.ProjectionByTheta[ 2. ]
    assert batch._projectionByTheta is not None

    # observations : target aligned with each prediction
    predicted = projection[ 'Predictions' ].notna().to_numpy()
    assert allclose( projection[ 'Observations' ].to_numpy()[ predicted ],
                     batch.observations, equal_nan = True )


#-------------------------------------------------------------------
def test_smap_batch_theta_invalid() :
    '''Missing, empty, repeated, non-finite and non-numeric theta are
       rejected, each with its own message.'''
    data, kwargs = _NoTheta( 'plain' )

    invalid = [ ( None,        'theta required' ),
                ( [],          'SMapBatch.*empty' ),
                ( [ 1., 1. ],  'SMapBatch.*unique' ),
                ( [ 1., 1 ],   'SMapBatch.*unique' ),
                ( [ 1., nan ], 'SMapBatch.*finite' ),
                ( [ 1., 'a' ], 'SMapBatch.*number' ),
                ( '1 2',       'SMapBatch.*number' ) ]

    for theta, message in invalid :
        with pytest.raises( ValueError, match = message ) :
            EDM.SMapBatch( data, theta = theta, **kwargs )


#-------------------------------------------------------------------
# Library size errors
#-------------------------------------------------------------------
def test_library_size_errors() :
    '''validLib leaving no library, or fewer rows than knn, names
       SMapBatch. knn above the library size is a clear error for SMap,
       SMapBatch and Simplex, not an IndexError or a broadcast failure.
       knn equal to the library size is the boundary and must run : without
       exclusion nothing is lost and nothing warns, with overlap and
       exclusionRadius every row is short of knn and each function says so.
       lib = [ 1, 150 ] with E = 2, tau = -1, Tp = 1 leaves 148 library
       rows.'''
    data, kwargs = Cases[ 'plain' ]
    none = dict( kwargs, validLib = [ False ] * data.shape[0] )
    with pytest.raises( ValueError, match = 'SMapBatch.*No valid library' ) :
        EDM.SMapBatch( data, **none )

    few = [ i in ( 5, 6, 7 ) for i in range( data.shape[0] ) ]
    few = dict( kwargs, knn = 10, validLib = few )
    with pytest.raises( ValueError, match = 'SMapBatch.*less than knn' ) :
        EDM.SMapBatch( data, **few )

    overlap  = dict( columns = 'x', target = 'x', E = 2, lib = [ 1, 150 ],
                     pred = [ 1, 150 ], exclusionRadius = 5 )
    disjoint = dict( overlap, pred = [ 151, 198 ], exclusionRadius = 0 )

    for function in ( EDM.SMap, EDM.SMapBatch, EDM.Simplex ) :
        extra = {} if function is EDM.Simplex else dict( theta = 1. )

        # above the library : error, raised before anything else
        with pytest.raises( ValueError,
                            match = 'exceeds the library size 148' ) :
            function( circle, knn = 149, **overlap, **extra )

        # the boundary, nothing lost : runs, and no warning at all
        with warnings.catch_warnings() :
            warnings.simplefilter( 'error' )
            function( circle, knn = 148, **disjoint, **extra )

        # the boundary, exclusion : every row is short of knn
        with pytest.warns( UserWarning, match = 'Fewer than knn=148' ) :
            function( circle, knn = 148, **overlap, **extra )


#-------------------------------------------------------------------
# nan target with ignoreNan False : follows SMap
#-------------------------------------------------------------------
def test_smap_batch_nan_target() :
    '''Predictions with a nan-target neighbor are nan in projection,
       variance and coefficients, singular values are still reported,
       all as SMap. knn 0 : every prediction, knn 20 : only some.'''
    kwargs = dict( columns = 'x', target = 'y', E = 2, lib = [ 1, 100 ],
                   pred = [ 101, 198 ], theta = 2., ignoreNan = False )

    for knn in ( 0, 20 ) :
        with pytest.warns( UserWarning, match = 'nan target' ) :
            batch = EDM.SMapBatch( circleNanTarget, returnObject = True,
                                   knn = knn, **kwargs )
        smap = EDM.SMap( circleNanTarget, returnObject = True, knn = knn,
                         **kwargs )

        _AssertParity( batch, smap )

        nanRows = isnan( smap.projection )
        assert nanRows.any()
        assert ( knn != 0 ) == ( not nanRows.all() )
        assert not isnan( batch.singularValuesTheta[ 0 ][ nanRows ] ).any()


#-------------------------------------------------------------------
# Effective neighbors and the under-determined warning
#-------------------------------------------------------------------
def test_smap_batch_effective_neighbors() :
    '''theta 0 weights every neighbor 1 : (sum w)^2 / sum w^2 is the
       neighbor count, here knn for every prediction. Stronger
       localization leaves fewer neighbors carrying the fit.'''
    data, kwargs = Cases[ 'plain' ]
    batch = EDM.SMapBatch( data, returnObject = True,
                           **dict( kwargs, theta = 0. ) )
    assert allclose( batch.effectiveNeighborsTheta[ 0 ], batch.knn )

    data, kwargs = _NoTheta( 'multivar' )
    batch = EDM.SMapBatch( data, theta = ThetaSeq, returnObject = True,
                           **kwargs )
    assert ( diff( batch.effectiveNeighborsTheta, axis = 0 ) <= 1e-12 ).all()


#-------------------------------------------------------------------
def test_smap_batch_under_determined_warning() :
    '''One warning per call, however many thetas and rows are affected,
       naming the affected thetas, elided when there are many, and absent
       when the fit is well determined.'''
    data, kwargs = _NoTheta( 'multivar' )

    found = _EffectiveWarnings( EDM.SMapBatch, data, theta = 50., **kwargs )
    assert len( found ) == 1
    assert 'theta=50' in str( found[ 0 ].message )
    assert 'E+1 = 4' in str( found[ 0 ].message )

    found = _EffectiveWarnings( EDM.SMapBatch, data, theta = ThetaSeq,
                                **kwargs )
    assert len( found ) == 1
    assert 'theta=50' in str( found[ 0 ].message )
    assert 'theta=0.1' not in str( found[ 0 ].message )

    found = _EffectiveWarnings( EDM.SMapBatch, data,
                                theta = [ 20., 30., 40., 50., 60., 80.,
                                          100., 150. ], **kwargs )
    assert len( found ) == 1
    assert 'more thetas' in str( found[ 0 ].message )

    data, kwargs = Cases[ 'plain' ]
    assert _EffectiveWarnings( EDM.SMapBatch, data, **kwargs ) == []

    # warnUnderDetermined False : no warning, the numbers are still kept
    data, kwargs = _NoTheta( 'multivar' )
    batch = EDM.SMapBatch( data, theta = 50., returnObject = True,
                           warnUnderDetermined = False, **kwargs )
    assert batch.effectiveNeighborsTheta is not None
    assert ( batch.effectiveNeighborsTheta < 4 ).any()
    assert _EffectiveWarnings( EDM.SMapBatch, data, theta = 50.,
                               warnUnderDetermined = False, **kwargs ) == []


#-------------------------------------------------------------------
# AuxFunc helpers shared with FindNeighbors()
#-------------------------------------------------------------------
def test_FilterValidLib() :
    '''Valid rows kept in library order, errors carry the caller.'''
    valid = [ False, True, True, False, False, True,
              False, False, False, False ]
    out = FilterValidLib( [ 5, 3, 1, 9 ], valid, 10, 2, 'X' )
    assert list( out ) == [ 5, 1 ]

    with pytest.raises( ValueError, match = 'X : No valid library' ) :
        FilterValidLib( [ 0, 3 ], valid, 10, 1, 'X' )

    with pytest.raises( ValueError, match = 'X : valid library size 1' ) :
        FilterValidLib( [ 5, 3 ], valid, 10, 2, 'X' )


#-------------------------------------------------------------------
def test_ExclusionMask() :
    '''Radius, self-match and no-exclusion masks and their shapes.'''
    pred = [ 1, 2 ]

    # radius : |pred - lib| <= 1, also removes the self-match
    mask = ExclusionMask( pred, [ 0, 1, 2, 3 ], 1, False )
    assert mask.astype( int ).tolist() == [ [ 1, 1, 1, 0 ], [ 0, 1, 1, 1 ] ]

    # self-match only
    mask = ExclusionMask( pred, [ 0, 1, 2 ], 0, True )
    assert mask.astype( int ).tolist() == [ [ 0, 1, 0 ], [ 0, 0, 1 ] ]

    # neither : all False, shape of neighbor matrix
    mask = ExclusionMask( pred, array( [ [ 0, 1 ], [ 2, 3 ] ] ), 0, False )
    assert mask.shape == ( 2, 2 ) and not mask.any()
