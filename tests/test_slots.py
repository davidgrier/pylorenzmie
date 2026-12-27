'''A signal connects to a ``@Slot`` method, not to a plain one or a lambda.

A plain method or a lambda goes through a proxy object of PyQt, which keeps
what a lambda refers to alive, runs in the thread of the proxy, and gets a
queued call when its sender is destroyed.  A method that is decorated with
``Slot`` is a direct connection.  This test reads the sources, so it needs no
Qt binding, and finds a connection when it is written.
'''

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ('lmtool', 'ecolitool')


def trees() -> dict[str, ast.Module]:
    return {path.relative_to(ROOT).as_posix():
            ast.parse(path.read_text(encoding='utf-8'))
            for folder in FOLDERS
            for path in sorted((ROOT / folder).rglob('*.py'))}


def is_slot(function: ast.FunctionDef) -> bool:
    return any('Slot' in ast.unparse(d) for d in function.decorator_list)


def plain_methods(modules: dict[str, ast.Module]) -> set[str]:
    '''Names of the methods that some class defines without ``@Slot``.'''
    return {function.name
            for tree in modules.values()
            for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef)
            for function in cls.body
            if isinstance(function, ast.FunctionDef)
            and not is_slot(function)}


def wrong_connections(modules: dict[str, ast.Module]) -> list[str]:
    '''The ``x.connect(...)`` calls to a lambda or to a plain method.'''
    plain = plain_methods(modules)
    found = []
    for name, tree in modules.items():
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == 'connect' and node.args):
                continue
            target = node.args[0]
            if (isinstance(target, ast.Lambda)
                    or (isinstance(target, ast.Attribute)
                        and target.attr in plain)):
                found.append(f'{name}:{node.lineno} {ast.unparse(target)}')
    return found


class TestSlots(unittest.TestCase):

    def test_connected_methods_are_slots(self):
        self.assertEqual(wrong_connections(trees()),
                         [],
                         'connect to a method with @Slot')

    def test_a_wrong_connection_is_found(self):
        source = '''
class Window:
    def __init__(self):
        self.a.connect(self.plain)
        self.a.connect(self.child.plain)
        self.a.connect(lambda value: None)
        self.a.connect(self.slot)
        self.a.connect(self.signal)

    def plain(self): ...

    @Slot()
    def slot(self): ...
'''
        found = wrong_connections({'w.py': ast.parse(source)})
        self.assertEqual([f.split()[0] for f in found],
                         ['w.py:4', 'w.py:5', 'w.py:6'])


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
