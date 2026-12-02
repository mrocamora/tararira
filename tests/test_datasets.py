"""Tests of the download of the query dataset (offline, with a local zip file)."""

import hashlib
import zipfile

import pytest

from tararira.datasets import download_queries


@pytest.fixture
def fake_zip(tmp_path):
    """A zip file like the one on Zenodo, plus macOS metadata and a path
    outside the destination folder, which must be ignored."""
    zip_file = tmp_path / 'queries.zip'
    with zipfile.ZipFile(zip_file, 'w') as z:
        z.writestr('queries/', '')
        z.writestr('queries/query_001_01_072_secret.wav', b'RIFF1')
        z.writestr('queries/query_002_01_094_fornoone.wav', b'RIFF2')
        z.writestr('queries/.DS_Store', b'x')
        z.writestr('__MACOSX/queries/._query_001_01_072_secret.wav', b'x')
        z.writestr('../evil.wav', b'x')
    md5 = hashlib.md5(zip_file.read_bytes()).hexdigest()
    return zip_file.as_uri(), md5


def test_download_and_extract(tmp_path, fake_zip):
    url, md5 = fake_zip
    data_dir = tmp_path / 'audio'
    queries_dir = download_queries(data_dir, verbose=False, url=url, md5=md5)
    assert queries_dir == data_dir / 'queries'
    names = sorted(p.name for p in queries_dir.iterdir())
    assert names == ['query_001_01_072_secret.wav', 'query_002_01_094_fornoone.wav']
    assert (queries_dir / 'query_002_01_094_fornoone.wav').read_bytes() == b'RIFF2'
    # nothing else is left in the data folder (no zip, no temporary folders)
    assert sorted(p.name for p in data_dir.iterdir()) == ['queries']
    assert not (tmp_path / 'evil.wav').exists()


def test_existing_queries_are_kept(tmp_path, fake_zip):
    url, md5 = fake_zip
    queries_dir = tmp_path / 'queries'
    queries_dir.mkdir()
    (queries_dir / 'mine.wav').write_bytes(b'mine')
    download_queries(tmp_path, verbose=False, url=url, md5=md5)
    assert [p.name for p in queries_dir.iterdir()] == ['mine.wav']
    # with force, they are replaced by the downloaded ones
    download_queries(tmp_path, force=True, verbose=False, url=url, md5=md5)
    assert len(list(queries_dir.glob('*.wav'))) == 2
    assert not (queries_dir / 'mine.wav').exists()


def test_checksum_mismatch(tmp_path, fake_zip):
    url, _ = fake_zip
    with pytest.raises(IOError, match='Checksum'):
        download_queries(tmp_path / 'audio', verbose=False, url=url, md5='0' * 32)
    assert not (tmp_path / 'audio' / 'queries').exists()


def test_download_melodies_audio(tmp_path):
    from tararira.datasets import download_melodies_audio
    zip_file = tmp_path / 'melodies_audio.zip'
    with zipfile.ZipFile(zip_file, 'w') as z:
        z.writestr('melodies_audio/1', '0.5\t0.25\t60\n')
        z.writestr('melodies_audio/2', '1.0\t0.5\t62\n')
        z.writestr('melodies_audio/database.csv', '1;Song;Album\n')
        z.writestr('__MACOSX/melodies_audio/._1', 'x')
    md5 = hashlib.md5(zip_file.read_bytes()).hexdigest()
    db_dir = download_melodies_audio(tmp_path / 'data', verbose=False, url=zip_file.as_uri(), md5=md5)
    assert db_dir == tmp_path / 'data' / 'melodies_audio'
    assert sorted(p.name for p in db_dir.iterdir()) == ['1', '2', 'database.csv']
