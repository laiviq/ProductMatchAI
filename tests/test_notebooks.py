import ast
import importlib
from pathlib import Path
import xml.etree.ElementTree as ET
import nbformat

ROOT=Path(__file__).resolve().parents[1]


def test_notebook_code_and_project_imports():
    notebooks=sorted((ROOT/'notebooks').glob('*.ipynb'))
    assert len(notebooks)==9
    for path in notebooks:
        notebook=nbformat.read(path,as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type!='code':continue
            tree=ast.parse(cell.source,filename=str(path))
            compile(tree,str(path),'exec')
            for node in ast.walk(tree):
                if isinstance(node,ast.ImportFrom) and (node.module or '').startswith(('src.','scripts.')):
                    module=importlib.import_module(node.module)
                    for alias in node.names:
                        assert hasattr(module,alias.name),(path.name,node.module,alias.name)


def test_pycharm_configuration_uses_project_interpreter():
    for path in (ROOT/'.run').glob('*.run.xml'):
        config=ET.parse(path)
        home=config.find(".//option[@name='SDK_HOME']")
        inherited=config.find(".//option[@name='IS_MODULE_SDK']")
        working=config.find(".//option[@name='WORKING_DIRECTORY']")
        assert home.attrib['value']==''
        assert inherited.attrib['value']=='true'
        assert working.attrib['value']=='$PROJECT_DIR$'
