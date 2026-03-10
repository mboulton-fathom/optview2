from __future__ import annotations
from typing import TYPE_CHECKING, Iterable, TypeVar, Any
from multiprocessing import Pool
from tqdm import tqdm

if TYPE_CHECKING:
    from collections.abc import Callable


T = TypeVar("T")


def _parallel_map_wrapper(params: tuple[Callable[..., T], Any, tuple[Any, ...]]) -> T:
    """Top-level helper to allow pickling for multiprocessing."""
    func, item, args = params
    return func(item, *args)


def parallel_map(
    func: Callable[..., T], iterable: Iterable[Any], processes: int, *args: Any
) -> list[T]:
    """
    A parallel map function that reports on its progress.

    Applies `func` to every item of `iterable` and returns a list of the
    results. If `processes` is greater than one, a process pool is used to run
    the functions in parallel.
    """
    total = len(iterable) if hasattr(iterable, "__len__") else None

    if (processes or 0) > 1:
        # Bundle the function and constant args with each item
        tasks = ((func, item, args) for item in iterable)
        with Pool(processes=processes) as pool:
            return list(tqdm(pool.imap(_parallel_map_wrapper, tasks), total=total))
    else:
        # Use a generator for consistency and correct arg handling
        return list(tqdm((func(item, *args) for item in iterable), total=total))
