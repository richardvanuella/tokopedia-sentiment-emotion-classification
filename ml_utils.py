# ml_utils.py
import re
from functools import lru_cache
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

stemmer = StemmerFactory().create_stemmer()

NEGASI = {"tidak", "bukan", "belum", "kurang", "jangan"}
STOPWORDS = (set(StopWordRemoverFactory().get_stop_words()) - NEGASI) | {"nya"}

SLANG = {"bgt": "banget", "gk": "tidak", "ga": "tidak", "gak": "tidak",
         "tdk": "tidak", "tp": "tapi", "cepet": "cepat",
         "yg": "yang", "udah": "sudah", "aja": "saja", "pake": "pakai",
         "terimakasih": "terima kasih", "trims": "terima kasih", "makasih": "terima kasih",
         "packaging": "packing", "bgs": "bagus", "mantul": "mantap", "blm": "belum", "krn": "karena"}


def bersihkan(teks):
    teks = teks.casefold()
    teks = re.sub(r"[^a-z\s]", " ", teks)       # hanya huruf dan spasi
    teks = re.sub(r"(.)\1{2,}", r"\1", teks)    # "baguuus" -> "bagus"
    teks = re.sub(r"\btidak+\b", "tidak", teks) # "tidakk" -> "tidak" (opsi C)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


def normalisasi(teks):
    return " ".join(SLANG.get(k, k) for k in teks.split())


def hapus_stopword(teks):
    return " ".join(k for k in teks.split() if k not in STOPWORDS)

@lru_cache(maxsize=None)
def stem_kata(kata):
    return stemmer.stem(kata)            # hasil disimpan: kata yang sama tidak perlu di-stem ulang

def preprocess(teks):
    teks = hapus_stopword(normalisasi(bersihkan(teks)))
    return " ".join(k if k in NEGASI else stem_kata(k) for k in teks.split())