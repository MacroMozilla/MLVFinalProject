from line_profiler import LineProfiler
import functools

def line_profiled(func):
    """逐行 profile 某个函数，运行后打印耗时明细"""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        lp = LineProfiler()
        lp.add_function(func)
        lp_wrapper = lp(func)
        result = lp_wrapper(*args, **kwargs)
        lp.print_stats()
        return result
    return wrapper
