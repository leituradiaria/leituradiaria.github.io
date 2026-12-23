import unicodedata
A={'\u0301':'ˈ','\u0302':'ˌ','\u0303':'\u0303'}
def letras(s):
    """Letras em vez de fonemas: sem espeak-ng. Agudo = ˈ, circunflexo = ˌ, til fica. A app faz a mesma conversão em JS."""
    o=''
    for c in unicodedata.normalize('NFD',s.lower().replace('ç','s').replace('–','-').replace('—','-').replace('…','...')):
        if c in A: o+=A[c]
        elif c in " !',-.:;?" or 'a'<=c<='z': o+=c
    return ' '.join(o.split())
if __name__=='__main__':
    assert letras('Ação à avó, você!')=='asa\u0303o a avoˈ, voceˌ!', letras('Ação à avó, você!')
