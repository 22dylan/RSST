# -*- mode: python -*-

a = Analysis(['../src/storm_selection_gui_ATT5.py'],
             pathex=['../src'],
             binaries=[],
             datas=[('../src/data_dependencies', 'data_dependencies')],
             hiddenimports=[],
             hookspath=[],
             runtime_hooks=[],
             excludes=[])
pyz = PYZ(a.pure)
exe = EXE(pyz,
          a.scripts,
          a.binaries,
          a.datas,
          [],
          name='Representative Storm Selection Tool',
          debug=False,
          strip=False,
          upx=True,
          console=True )
