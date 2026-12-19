"""Read the official primitive-only pickle without allowing arbitrary globals."""
import pickle
from collections import defaultdict
from pathlib import Path


class MetadataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'collections' and name == 'defaultdict':
            return defaultdict
        if module in ('builtins', '__builtin__') and name in ('set', 'frozenset'):
            return {'set': set, 'frozenset': frozenset}[name]
        raise pickle.UnpicklingError(f'Unexpected global: {module}.{name}')


def load_metadata(path):
    with Path(path).open('rb') as handle:
        data = MetadataUnpickler(handle).load()
    if not isinstance(data, dict):
        raise ValueError('Expected subset dictionary')
    return {k: set(map(str, v)) for k, v in data.items()}


if __name__ == '__main__':
    data = load_metadata('data/raw/metashift/full-candidate-subsets.pkl')
    cats = {k[4:-1]: v for k, v in data.items() if k.startswith('cat(')}
    dogs = {k[4:-1]: v for k, v in data.items() if k.startswith('dog(')}
    ambiguous = set.union(*cats.values()) & set.union(*dogs.values())
    print('Subsets:', len(data), 'ambiguous cat/dog IDs:', len(ambiguous))
    for context in sorted(cats.keys() & dogs.keys(), key=lambda c: -min(len(cats[c]-ambiguous), len(dogs[c]-ambiguous))):
        print(context, len(cats[context]-ambiguous), len(dogs[context]-ambiguous))
