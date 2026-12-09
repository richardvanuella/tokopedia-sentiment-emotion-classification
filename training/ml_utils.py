# ml_utils.py
import re
from functools import lru_cache
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

stemmer = StemmerFactory().create_stemmer()

NEGASI = {"tidak", "bukan", "belum", "kurang", "jangan"}
STOPWORDS = (set(StopWordRemoverFactory().get_stop_words()) - NEGASI) | {"nya"}

SLANG = {  'yg': 'yang', 'ga': 'tidak', 'gak': 'tidak', 'gk': 'tidak', 'nggak': 'tidak', 'enggak': 'tidak',
    'bgt': 'banget', 'bgtt': 'banget', 'bngt': 'banget', 'dg': 'dengan', 'dgn': 'dengan',
    'utk': 'untuk', 'u/': 'untuk', 'krn': 'karena', 'karna': 'karena', 'sdh': 'sudah', 'udh': 'sudah',
    'blm': 'belum', 'brg': 'barang', 'brng': 'barang', 'bs': 'bisa', 'bisa2': 'bisa',
    'tp': 'tapi', 'tpi': 'tapi', 'klo': 'kalau', 'kl': 'kalau', 'kalo': 'kalau',
    'sy': 'saya', 'aku': 'saya', 'aq': 'saya', 'gw': 'saya', 'gue': 'saya',
    'km': 'kamu', 'lu': 'kamu', 'lo': 'kamu', 'sis': 'kakak', 'min': 'admin',
    'ok': 'oke', 'oke': 'oke', 'sip': 'bagus', 'mantap': 'bagus', 'mantul': 'bagus',
    'good': 'bagus', 'nice': 'bagus', 'best': 'terbaik', 'bad': 'buruk', 'zonk': 'buruk',
    'ori': 'original', 'kw': 'palsu', 'fake': 'palsu', 'real': 'asli', 'pict': 'gambar',
    'realpict': 'asli', 'dtg': 'datang', 'nyampe': 'sampai', 'sampe': 'sampai',
    'cepet': 'cepat', 'cpt': 'cepat', 'lemot': 'lambat', 'lamaa': 'lama',
    'packing': 'kemasan', 'paking': 'kemasan', 'pack': 'kemasan', 'bubble': 'gelembung',
    'wrap': 'bungkus', 'seller': 'penjual', 'penjualnya': 'penjual', 'toko': 'penjual',
    'respon': 'tanggapan', 'fast': 'cepat', 'slow': 'lambat', 'ramah': 'baik',
    'puas': 'puas', 'kecewa': 'kecewa', 'nyesel': 'menyesal', 'rugi': 'rugi',
    'rekomen': 'rekomendasi', 'rekomend': 'rekomendasi', 'recommended': 'rekomendasi', 'rekomended': 'rekomendasi',
    'dk': 'di',
    'worth': 'layak', 'price': 'harga', 'murah': 'murah', 'mahal': 'mahal',
    'hrg': 'harga', 'kualitas': 'kualitas', 'kwlitas': 'kualitas', 'bhn': 'bahan',
    'bgs': 'bagus', 'jlk': 'jelek', 'ancur': 'hancur', 'rusak': 'rusak', 'pecah': 'pecah',
    'bocor': 'bocor', 'penyok': 'penyok', 'cacat': 'cacat', 'sesuai': 'sesuai',
    'pesanan': 'pesanan', 'order': 'pesan', 'orderan': 'pesanan', 'exp': 'kadaluarsa',
    'expired': 'kadaluarsa', 'mksh': 'terima kasih', 'makasih': 'terima kasih',
    'thx': 'terima kasih', 'thanks': 'terima kasih', 'tq': 'terima kasih', 'tks': 'terima kasih',
    'smg': 'semoga', 'smoga': 'semoga', 'sukses': 'sukses', 'lancar': 'lancar', 'berkah': 'berkah',
    'jgn': 'jangan', 'aj': 'saja', 'aja': 'saja', 'doang': 'saja', 'bener': 'benar',
    'bnr': 'benar', 'beneran': 'benaran', 'emg': 'memang', 'emang': 'memang',
    'pdhl': 'padahal', 'pdhal': 'padahal', 'gpp': 'tidak apa apa', 'gapapa': 'tidak apa apa',
    'msh': 'masih', 'msih': 'masih', 'dlm': 'dalam', 'dr': 'dari', 'dri': 'dari',
    'kpd': 'kepada', 'spt': 'seperti', 'kyk': 'seperti', 'kayak': 'seperti',
    'jg': 'juga', 'jga': 'juga', 'lg': 'lagi', 'lgi': 'lagi', 'skrg': 'sekarang',
    'skg': 'sekarang', 'bsk': 'besok', 'kmrn': 'kemarin', 'kmren': 'kemarin',
    'thn': 'tahun', 'bln': 'bulan', 'mgg': 'minggu', 'hr': 'hari',
    'dpt': 'dapat', 'dapet': 'dapat', 'beli': 'beli', 'bli': 'beli',
    'pake': 'pakai', 'pk': 'pakai', 'pke': 'pakai', 'coba': 'coba', 'cb': 'coba',
    'liat': 'lihat', 'lht': 'lihat', 'tau': 'tahu', 'tw': 'tahu',
    'kasih': 'beri', 'ksh': 'beri', 'bikin': 'buat', 'bkin': 'buat',
    'bilang': 'kata', 'blg': 'kata', 'tanya': 'tanya', 'tny': 'tanya',
    'jawab': 'jawab', 'jwb': 'jawab', 'kirim': 'kirim', 'krm': 'kirim',
    'pengiriman': 'pengiriman', 'kurir': 'kurir', 'ekspedisi': 'ekspedisi',
    'aman': 'aman', 'rapi': 'rapi', 'rapih': 'rapi', 'tebal': 'tebal', 'tipis': 'tipis',
    'kecil': 'kecil', 'gede': 'besar', 'bsr': 'besar', 'panjang': 'panjang', 'pendek': 'pendek',
    'berat': 'berat', 'ringan': 'ringan', 'pas': 'pas', 'cocok': 'cocok',
    'enak': 'enak', 'lezat': 'enak', 'gurih': 'gurih', 'manis': 'manis', 'asin': 'asin',
    'pedas': 'pedas', 'pedes': 'pedas', 'pahit': 'pahit', 'asem': 'asam', 'asam': 'asam',
    'segar': 'segar', 'seger': 'segar', 'wangi': 'wangi', 'harum': 'wangi', 'bau': 'bau',
    'nyaman': 'nyaman', 'adem': 'sejuk', 'panas': 'panas', 'dingin': 'dingin',
    'lembut': 'lembut', 'halus': 'halus', 'kasar': 'kasar', 'keras': 'keras', 'empuk': 'empuk',
    'awet': 'awet', 'tahan': 'tahan', 'kuat': 'kuat', 'kokoh': 'kuat', 'ringkih': 'rapuh',
    'berfungsi': 'berfungsi', 'fungsi': 'fungsi', 'nyala': 'nyala', 'mati': 'mati',
    'error': 'rusak', 'eror': 'rusak', 'gagal': 'gagal', 'berhasil': 'berhasil',
    'lengkap': 'lengkap', 'komplit': 'lengkap', 'kurang': 'kurang', 'lebih': 'lebih',
    'bonus': 'bonus', 'free': 'gratis', 'gratis': 'gratis', 'diskon': 'diskon', 'promo': 'promo',
    'pelayanan': 'pelayanan', 'service': 'pelayanan', 'servis': 'pelayanan',
    'bintang': 'bintang', 'star': 'bintang', 'pokoknya': 'intinya', 'overall': 'keseluruhan',
    'next': 'berikutnya', 'repeat': 'ulang', 'langganan': 'langganan'}


def bersihkan(teks):
    # Lindungi singkatan teknis GaN bila ditulis bersama kepanjangannya.
    teks = re.sub(r"\bgan\b(?=\s*\(\s*gallium\s+nitride\s*\))", " ", teks, flags=re.IGNORECASE)
    teks = teks.casefold()
    teks = re.sub(r"[^a-z\s]", " ", teks)       # hanya huruf dan spasi
    teks = re.sub(r"(.)\1{2,}", r"\1", teks)    # "baguuus" -> "bagus"
    teks = re.sub(r"\btidak+\b", "tidak", teks) # "tidakk" -> "tidak" (opsi C)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


def normalisasi(teks):
    teks = " ".join(SLANG.get(k, k) for k in teks.split())
    # Idiom ini menyatakan rekomendasi positif meskipun memuat kata "rugi" dan negasi.
    teks = re.sub(
        r"\brugi\s+kalau\s+tidak\s+beli\b",
        "bagus rekomendasi beli",
        teks,
    )
    return teks


def hapus_stopword(teks):
    return " ".join(k for k in teks.split() if k not in STOPWORDS)

@lru_cache(maxsize=None)
def stem_kata(kata):
    return stemmer.stem(kata)            # hasil disimpan: kata yang sama tidak perlu di-stem ulang

def preprocess(teks):
    teks = hapus_stopword(normalisasi(bersihkan(teks)))
    return " ".join(k if k in NEGASI else stem_kata(k) for k in teks.split())
