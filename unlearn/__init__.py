from .GA import GA,GA_l1
from .GA_withretain import GA_withretain,GA_withretain_l1
from .RL import RL,RL_l1
from .FT import FT,FT_l1
from .blindspot import blindspot,blindspot_l1
from .fisher import fisher,fisher_new
from .retrain import retrain
from .impl import load_unlearn_checkpoint, save_unlearn_checkpoint
from .Wfisher import Wfisher
from .ssd import ssd,ssd1
from .RL_pro import RL_proximal
from .boundary_ex import boundary_expanding
from .boundary_sh import boundary_shrink




def get_unlearn_method(name):
    """method usage:

    function(data_loaders, model, criterion, args)"""
    if name == "RL":
        return RL
    elif name == "RL_l1":
        return RL_l1
    elif name == "GA":
        return GA
    elif name == "GA_withretain":
        return GA_withretain
    elif name == "GA_withretain_l1":
        return GA_withretain_l1
    elif name == "FT":
        return FT
    elif name == "FT_l1":
        return FT_l1
    elif name == "blindspot":
        return blindspot
    elif name == "blindspot_l1":
        return blindspot_l1
    elif name == "fisher":
        return fisher
    elif name == "retrain":
        return retrain
    elif name == "fisher_new":
        return fisher_new
    elif name == "wfisher":
        return Wfisher
    elif name == "ssd":
        return ssd
    elif name == "ssd1":
        return ssd1
    elif name == "GA_l1":
        return GA_l1
    elif name == "boundary_expanding":
        return boundary_expanding
    elif name == "boundary_shrink":
        return boundary_shrink
    elif name == "RL_proximal":
        return RL_proximal
    else:
        raise NotImplementedError(f"Unlearn method {name} not implemented!")
