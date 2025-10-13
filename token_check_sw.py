from transformers import AutoTokenizer

def main():
    model = 'google/gemma-2-2b'
    tok = AutoTokenizer.from_pretrained(model)
    nouns = ['dog', 'fruit', 'olives']
    for noun2 in nouns:
        s = 'a ' + noun2
        ids = tok.encode(s, add_special_tokens=False)
        pieces = [tok.decode([i]) for i in ids]
        print('MODEL:', model)
        print('STRING:', repr(s))
        print('IDS:', ids)
        print('PIECES:', [p.encode('unicode_escape').decode() for p in pieces])
        if len(ids) > 2:
            print('INDEX_2:', pieces[2].encode('unicode_escape').decode())
        else:
            print('INDEX_2: <N/A> len(ids)=', len(ids))
        print('-'*60)

if __name__ == '__main__':
    main()
