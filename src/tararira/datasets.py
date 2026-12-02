"""Download of the evaluation dataset from Zenodo.

The 106 sung queries used to evaluate the system in the Pattern Recognition
Letters paper, and the melody database with melodies transcribed from the
audio recordings, are published on Zenodo:

    Tararira QBH dataset: sung queries and melody databases for
    query-by-humming evaluation. https://doi.org/10.5281/zenodo.24750005

(The MIDI-based melody database is included in the package.)

Example
-------
>>> from tararira.datasets import download_queries, download_melodies_audio
>>> queries_dir = download_queries('audio')         # wav files in audio/queries/
>>> db_dir = download_melodies_audio('data')        # melody files in data/melodies_audio/
"""

import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ZENODO_RECORD = '24750005'
DATASET_DOI = '10.5281/zenodo.24750005'
DATASET_URL = f'https://doi.org/{DATASET_DOI}'

QUERIES_URL = f'https://zenodo.org/records/{ZENODO_RECORD}/files/queries.zip?download=1'
QUERIES_MD5 = '0f0ea005e9f406081e27650227134ac1'
QUERIES_FOLDER = 'queries'
NUM_QUERIES = 106

MELODIES_AUDIO_URL = (f'https://zenodo.org/records/{ZENODO_RECORD}/files/'
                      'melodies_audio.zip?download=1')
MELODIES_AUDIO_MD5 = '4c5b1dd6711b687b070015c527ba8e86'
MELODIES_AUDIO_FOLDER = 'melodies_audio'


def download_queries(data_dir, force=False, verbose=True, url=QUERIES_URL, md5=QUERIES_MD5):
    """Download the query dataset from Zenodo and extract it in ``data_dir``.

    The wav files end up in ``<data_dir>/queries/``. If that folder already
    contains wav files, nothing is downloaded (unless ``force`` is True).

    Parameters
    ----------
    data_dir : str or Path
        Folder where the ``queries`` folder is created (e.g. ``audio``).
    force : bool
        Download and extract the dataset again, replacing the existing folder.
    verbose : bool
        Print progress messages.
    url, md5 : str
        Location of ``queries.zip`` and its MD5 checksum (the defaults point
        to the Zenodo record).

    Returns
    -------
    Path
        The folder with the query wav files.
    """
    return _download_dataset(data_dir, QUERIES_FOLDER, '.wav', 'queries', force, verbose,
                             url, md5)


def download_melodies_audio(data_dir, force=False, verbose=True, url=MELODIES_AUDIO_URL,
                            md5=MELODIES_AUDIO_MD5):
    """Download the melody database with melodies transcribed from the audio
    recordings from Zenodo and extract it in ``data_dir``.

    The melody files (named 1 to 208, as in the MIDI-based database of the
    package) end up in ``<data_dir>/melodies_audio/``. If that folder already
    exists and is not empty, nothing is downloaded (unless ``force`` is True).
    Parameters and return value as in ``download_queries``.
    """
    return _download_dataset(data_dir, MELODIES_AUDIO_FOLDER, None, 'database files', force,
                             verbose, url, md5)


def _download_dataset(data_dir, folder, suffix, what, force, verbose, url, md5):
    """Download a zip file with one folder and extract its files (those with
    the given suffix, or all if None) into ``<data_dir>/<folder>/``."""
    data_dir = Path(data_dir)
    target = data_dir / folder

    def files_in(d):
        return [p for p in d.iterdir() if p.is_file() and not p.name.startswith('.')
                and (suffix is None or p.suffix.lower() == suffix)]

    if target.is_dir() and files_in(target) and not force:
        if verbose:
            print(f'{len(files_in(target))} {what} already in {target}: nothing to download')
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir, prefix='.download_') as tmp:
        tmp = Path(tmp)
        zip_file = tmp / 'data.zip'
        if verbose:
            print(f'Downloading the {what} from Zenodo ({DATASET_URL})')
        _download(url, zip_file, verbose)

        checksum = _md5(zip_file)
        if md5 is not None and checksum != md5:
            raise IOError(f'Checksum of the downloaded file does not match '
                          f'(got {checksum}, expected {md5}). Please try again.')

        # extract into a temporary folder and move it to its place at the end,
        # so that an interrupted download never leaves an incomplete folder
        extracted = tmp / 'extracted'
        _extract_files(zip_file, extracted, folder, suffix)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(extracted / folder), str(target))

    if verbose:
        print(f'{len(files_in(target))} {what} extracted to {target}')
    return target


def _download(url, filename, verbose=True):
    """Download a URL to a file, showing the progress."""
    request = urllib.request.Request(url, headers={'User-Agent': 'tararira'})
    with urllib.request.urlopen(request) as response, open(filename, 'wb') as f:
        total = int(response.headers.get('Content-Length') or 0)
        done = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if verbose and total:
                sys.stdout.write(f'\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB')
                sys.stdout.flush()
    if verbose and total:
        sys.stdout.write('\n')


def _md5(filename):
    """MD5 checksum of a file."""
    h = hashlib.md5()
    with open(filename, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _extract_files(zip_file, dest, folder, suffix=None):
    """Extract the files of a folder of a zip file (only those with the given
    suffix, if not None).

    Other files (e.g. macOS metadata) and paths that would end up outside
    ``dest`` are ignored.
    """
    dest = Path(dest)
    (dest / folder).mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_file) as z:
        for member in z.infolist():
            parts = Path(member.filename).parts
            if (member.is_dir() or len(parts) != 2 or parts[0] != folder
                    or parts[1].startswith('.')
                    or (suffix is not None and not parts[1].lower().endswith(suffix))):
                continue
            with z.open(member) as src, open(dest / folder / parts[1], 'wb') as out:
                shutil.copyfileobj(src, out)
