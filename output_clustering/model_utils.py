import re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from nltk.stem import PorterStemmer

DOMAIN_STOPWORDS = frozenset({
    'does','did','doing','done','using','used','use','uses',
    'vulnerability','vulnerabilities','attacker','attackers',
    'allow','allows','allowed','allowing','issue','issues',
    'affected','affects','affecting','discover','discovered',
    'identified','found','version','versions','prior','earlier',
    'following','including','respectively','certain','cve',
    'manipulation','reported','described','exists','exist',
    'could','would','should','may','might','via'
})
PROTECTED = frozenset({
    'no','not','without','nor','sql','injection','xss','csrf',
    'buffer','overflow','remote','execution','execute','privilege',
    'authentication','authorization','traversal','memory','kernel',
    'denial','service','access','disclosure','bypass','code','command',
    'user','input','arbitrary','file','password','request','session',
    'attack','attacks','http','https','upload','download','validation',
    'sanitization','escape','permission','permissions','read','write'
})
STEMMER = PorterStemmer()

# Frasa template vendor (P4). Hanya frasa baku yang dihapus; isi teknis dipertahankan.
TEMPLATE_GROUPS = {
    'VulDB': [
        r'[^.]*\bvdb-\d+[^.]*\.?',
        r'(?:which )?(?:was |has been |is )?(?:classified|declared|rated) as (?:critical|problematic|low|medium|high|very critical)',
        r'\bunknown (?:code|part|functionality|processing|function)\b',
        r'\b(?:the )?manipulation(?: of the argument [^ ]+)?(?: with (?:the )?(?:input|value) [^ ]+)? (?:leads|results) to',
        r'the attack (?:can|may) be (?:launched|initiated|executed) remotely',
        r'it is possible to (?:launch|initiate) the attack remotely',
        r'the attack needs to be (?:approached|done|initiated) (?:locally|within the local network)',
        r'the exploit has been (?:disclosed to the public|made public) and (?:may|could) be used',
        r'note: the vendor was contacted early about this disclosure but did not respond in any way\.?'],
    'Oracle': [
        r'supported versions that are affected are',
        r'(?:easily|difficult to) exploitable vulnerability allows',
        r'successful attacks (?:of this vulnerability )?(?:can result in|require)',
        r'while the vulnerability is in [^,]*, attacks may significantly impact additional products(?: \(scope change\))?',
        r'cvss \d\.\d base score[^)]*\)', r'cvss vector: \([^)]*\)'],
    'Apple': [
        r'(?:the |this )?issue was addressed with improved', r'was addressed with improved',
        r'this issue is fixed in [^.]*(?:\.\d[^.]*)*\.?'],
    'Linux kernel': [r'the following vulnerability has been resolved:?'],
    'Android': [
        r'with no additional execution privileges needed', r'user interaction is (?:not )?needed for exploitation\.?',
        r'product: ?android ?versions?:.*$', r'android id: ?a-\d+'],
    'Patchstack': [r'this issue affects [^:]*: from n/a (?:through|before) [\w.\-]+', r'from n/a (?:through|before) [\w.\-]+'],
    'Wordfence': [r'in all versions up to,? and including,? [\w.\-]+', r'this makes it possible for'],
    'GitHub advisory': [
        r'users are (?:advised|encouraged|recommended) to (?:upgrade|update)[^.]*',
        r'there are no known workarounds(?: for this (?:vulnerability|issue))?',
        r'this (?:issue|vulnerability) (?:has been|is|was) (?:patched|fixed|addressed) in (?:version )?[\w.\-]+'],
    'ZDI': [
        r'user interaction is required to exploit this vulnerability in that the target must visit a malicious page or open a malicious file',
        r'the specific flaw exists within', r'an attacker can leverage this (?:vulnerability|in conjunction with other vulnerabilities)[^.]*',
        r'was zdi-can-\d+', r'on affected installations of'],
    'Saran umum': [r'(?:it is )?recommended to (?:upgrade|apply a patch|update)[^.]*'],
}
_TEMPLATE_RE = {g: [re.compile(p) for p in ps] for g, ps in TEMPLATE_GROUPS.items()}

def strip_templates(text, return_groups=False):
    # Hapus frasa template vendor dari teks (huruf kecil); opsional: kembalikan kelompok yang terdeteksi.
    if not isinstance(text, str):
        return ('', set()) if return_groups else ''
    t = text.lower(); found = set()
    for group, patterns in _TEMPLATE_RE.items():
        for p in patterns:
            new = p.sub(' ', t)
            if new != t:
                found.add(group); t = new
    return (t, found) if return_groups else t

def stop_sets(domain_stopwords=DOMAIN_STOPWORDS):
    stops = (set(ENGLISH_STOP_WORDS) | set(domain_stopwords)) - PROTECTED
    protected_stems = {STEMMER.stem(w) for w in PROTECTED}
    raw_stems = {STEMMER.stem(w) for w in stops}
    return stops, raw_stems - protected_stems, raw_stems & protected_stems

STOPS, STEM_STOPS, STEM_COLLISIONS = stop_sets()

def tokenize(text):
    if not isinstance(text, str):
        return []
    text = text.lower().strip()
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text = re.sub(r'\bcve-\d{4}-\d+\b', ' ', text)
    # Buang alamat hex/log panjang, tetapi pertahankan token huruf teknis.
    text = re.sub(r'\b0x[0-9a-f]+\b|\b[0-9a-f]{12,}\b', ' ', text)
    return re.findall(r'[a-z]{2,}', text)

def preprocess(text, mode, domain_stopwords=DOMAIN_STOPWORDS):
    if mode not in {'P1','P2','P3','P4'}:
        raise ValueError('Mode preprocessing tidak dikenal')
    if mode == 'P4':
        text = strip_templates(text)
    words = tokenize(text)
    if mode == 'P1':
        return ' '.join(words)
    stops, stem_stops, _ = stop_sets(domain_stopwords) if frozenset(domain_stopwords) != DOMAIN_STOPWORDS else (STOPS, STEM_STOPS, STEM_COLLISIONS)
    words = [w for w in words if w not in stops]
    if mode == 'P3':
        words = [STEMMER.stem(w) for w in words]
        words = [w for w in words if w not in stem_stops]
    return ' '.join(words)

def predict_text(text, bundle):
    result = {'text': text, 'cluster': None, 'cluster_name': None, 'distance': None,
              'status': 'input kosong atau bukan teks', 'distance_flag': None}
    if not isinstance(text, str) or not text.strip():
        return result
    clean = preprocess(text, bundle['preprocessing'], bundle['domain_stopwords'])
    if not clean:
        result['status'] = 'kosong setelah preprocessing'
        return result
    v = bundle['vectorizer'].transform([clean])
    if v.nnz == 0:
        result['status'] = 'token tidak dikenal'
        return result
    x = bundle['normalizer'].transform(bundle['svd'].transform(v))
    if not np.isfinite(x).all() or np.linalg.norm(x) <= 1e-12:
        result['status'] = 'vektor nol'
        return result
    model = bundle['model']
    cluster = int(model.predict(x)[0])
    distance = float(model.transform(x)[0, cluster])
    cutoff = bundle['distance_p95'].get(cluster, bundle['distance_p95_global'])
    result.update(cluster=cluster, cluster_name=bundle['cluster_names'].get(cluster, f'Cluster {cluster}'),
                  distance=distance, status='ok',
                  distance_flag='di atas P95 train' if distance > cutoff else 'dalam P95 train')
    return result
