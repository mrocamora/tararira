"""Tararira: a query-by-humming system.

Modules
-------
tararira.pitch          fundamental frequency tracking (YIN-like difference function)
tararira.onsets         note onset detection from band-wise energy envelopes
tararira.transcription  transcription of a sung query into notes
tararira.matching       melody coding and matching against the melody database
tararira.datasets       download of the query dataset from Zenodo

Example
-------
>>> import soundfile as sf
>>> from tararira.matching import matching
>>> y, fs = sf.read('audio/query_example.wav')
>>> candidates, results = matching(y, fs, verbose=1)

History
-------
Tararira was originally developed in Scilab by Ernesto López and Martín
Rocamora (2005). Martín Rocamora later wrote a Matlab version based on the
Scilab code; this package is a Python port of the Matlab version.

Copyright (C) 2005-2026 Ernesto López and Martín Rocamora.
Distributed under the GNU General Public License, version 3 or later
(see the LICENSE file).
"""

__version__ = '1.0.0'
__author__ = 'Ernesto López and Martín Rocamora'
__license__ = 'GPL-3.0-or-later'
