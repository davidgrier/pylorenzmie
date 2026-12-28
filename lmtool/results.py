'''Save the results of the fits of an lmtool session.'''

import json
import logging
from pathlib import Path
from typing import cast
import warnings

import pandas as pd

logger = logging.getLogger(__name__)


def merge_metadata(results: pd.DataFrame,
                   metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    '''Separate what the fits have in common from what differs.

    Parameters
    ----------
    results : pandas.DataFrame
        One row per particle.
    metadata : pandas.DataFrame
        What each fit held fixed and its settings, with the same rows.

    Returns
    -------
    results : pandas.DataFrame
        The results, with a column for each entry of the metadata that is
        not the same for every particle.  A parameter that was fitted for
        some of the particles and fixed for others is in one column.
    common : pandas.Series
        The entries that are the same for every particle.
    '''
    results = results.copy()
    common = {}
    for name in metadata.columns:
        values = pd.Series(metadata[name])
        entries = values.tolist()
        same = all(value == entries[0] for value in entries)   # NaN is not
        if name not in results and same:
            common[name] = entries[0]
        elif name in results:
            results[name] = results[name].where(results[name].notna(), values)
        else:
            results[name] = values
    return results, pd.Series(common, dtype=object)


def save_results(results: pd.DataFrame,
                 metadata: pd.Series,
                 filename: str) -> str:
    '''Write a table of results, one row per particle, and what goes with it.

    The format follows the suffix of the file name: ``.json``, ``.csv``, or
    HDF5 for anything else.  HDF5 needs PyTables; without it the results go to
    a JSON file instead, and the name that was written is returned.  A CSV
    file is a single table, so the metadata are columns of it, with the same
    value in every row.

    Parameters
    ----------
    results : pandas.DataFrame
        One row per particle, or per image if the index has a name, which is
        then saved too.
    metadata : pandas.Series
        Parameters that the fits held fixed, their settings and the name of
        the data file.
    filename : str
        Where to write.

    Returns
    -------
    filename : str
        The file that was written.
    '''
    path = Path(filename).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == '.csv':
        extra = {str(name): value for name, value in metadata.items()
                 if name not in results}
        label = results.index.name or 'particle'
        results.assign(**extra).to_csv(path, index_label=label)
        return str(path)
    if suffix != '.json':
        try:
            _save_hdf(results, metadata, path)
            return str(path)
        except ImportError:
            logger.warning('tables not installed; saving as JSON instead')
            path = path.with_suffix('.json')
    _save_json(results, metadata, path)
    return str(path)


def _save_hdf(results: pd.DataFrame, metadata: pd.Series, path: Path) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',
                                category=pd.errors.PerformanceWarning)
        results.to_hdf(path, key='results', mode='w')
        metadata.to_hdf(path, key='metadata')


def _save_json(results: pd.DataFrame, metadata: pd.Series, path: Path) -> None:
    if results.index.name:            # an index that says something
        results = results.reset_index()
    document = dict(metadata=json.loads(cast(str, metadata.to_json())),
                    results=json.loads(
                        cast(str, results.to_json(orient='records'))))
    path.write_text(json.dumps(document, indent=4))
