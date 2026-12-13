'''Python tools for EDM'''
# Local modules : EDM functions
from .API      import MakeBlock, Embed, Simplex, SMap, SMapBatch, CCM
from .API      import Multiview
from .API      import EmbedDimension, PredictInterval, PredictNonlinear
from .API      import PredictExclusionRadius
from .AuxFunc  import Examples, PlotObsPred, PlotCoeff, ComputeError
from .AuxFunc  import SurrogateData
from .LoadData import sampleData
# EDM applications
from .apps.CrossMap_Matrix  import CrossMap_Matrix
from .apps.CCM_Matrix       import CCM_Matrix
from .apps.EmbedDim_Columns import EmbedDim_Columns

__version__     = "2.6.0"
__versionDate__ = "2026-12-12"
