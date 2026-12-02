"""Mevcut oracledb/cx_Oracle bağlantısından parametreli SELECT oku.

Bağlantı açmak ve kimlik bilgilerini yönetmek bankanın ortamına aittir.
Bu modül bağlantıyı kapatmaz, commit/DDL yapmaz, parola veya DSN kaydetmez.
NUMBER alanları bu sorgunun cursor'unda Decimal alınır; global sürücü ayarı değişmez.

Dayanak: https://python-oracledb.readthedocs.io/en/stable/user_guide/sql_execution.html
cx_Oracle: https://cx-oracle.readthedocs.io/en/latest/user_guide/sql_execution.html
"""
from decimal import Decimal
import importlib
import re

import pandas as pd


def read_statement(sql):
    """Yürütücü tek SELECT/WITH sorgusu içindir; DDL/DML betiği çalıştırılmaz."""
    if not isinstance(sql,str) or 'SORGUNUZU_BURAYA_EKLEYIN' in sql:
        raise ValueError('Gerçek Oracle SELECT sorgusu henüz tanımlanmadı.')
    # Sadece komut türünü sınırlar; Oracle SQL'ini yeniden yazmaz veya değişken eklemez.
    tokens=re.sub(r"--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"",' ',sql,flags=re.S)
    tokens=tokens.strip().removesuffix(';').strip()
    words=re.findall(r'[A-Za-z_]+',tokens.upper())
    forbidden={'INSERT','UPDATE','DELETE','MERGE','DROP','ALTER','CREATE','TRUNCATE',
               'GRANT','REVOKE','COMMIT','ROLLBACK','BEGIN','DECLARE','INTO','RETURNING'}
    if not words or words[0] not in {'SELECT','WITH'} or forbidden.intersection(words) or ';' in tokens:
        raise ValueError('Veri çekme aşaması tek bir SELECT/WITH sorgusu kabul eder; DDL/DML çalıştırılmaz.')
    return sql.strip().removesuffix(';')


class OracleReader:
    """Kaynak takma adını mevcut bağlantıya bağla; iki Oracle sürücüsü de desteklenir.

    Örnek: OracleReader({'psand': psand_conn, 'verimprd': verim_conn}).
    Bağlantı nesneleri bellekte kalır; kaynak izine yalnız takma ad yazılır.
    """
    def __init__(self,connections,*,driver_name=None,arraysize=10000):
        if type(arraysize) is not int or arraysize<1:raise ValueError('arraysize pozitif tam sayı olmalı.')
        if driver_name not in {None,'oracledb','cx_Oracle'}:raise ValueError('Oracle sürücüsü geçersiz.')
        self.connections=dict(connections);self.driver_name=driver_name;self.arraysize=arraysize

    def read(self,connection_alias,sql,binds):
        sql=read_statement(sql)
        if connection_alias not in self.connections or self.connections[connection_alias] is None:
            raise ValueError('Oracle bağlantısını bağlayın: '+connection_alias)
        connection=self.connections[connection_alias]
        name=self.driver_name or type(connection).__module__.split('.')[0]
        if name not in {'oracledb','cx_Oracle'}:
            raise ValueError('driver_name ile oracledb veya cx_Oracle belirtin.')
        driver=importlib.import_module(name)
        number=getattr(driver,'DB_TYPE_NUMBER',None) or driver.NUMBER

        def numbers_as_decimal(cursor,*metadata):
            # oracledb: (cursor, FetchInfo); cx_Oracle: (cursor, name, type, size, precision, scale).
            dtype=metadata[0].type_code if len(metadata)==1 else metadata[1]
            if dtype==number:return cursor.var(Decimal,arraysize=cursor.arraysize)
            return None

        cursor=connection.cursor()
        try:
            cursor.arraysize=self.arraysize
            cursor.outputtypehandler=numbers_as_decimal
            # Tarihler/değerler SQL'e formatlanmaz. Oracle :ad parametreleri ayrı bağlanır.
            cursor.execute(sql,dict(binds))
            if cursor.description is None:raise ValueError('Sorgu bir sonuç tablosu döndürmedi.')
            columns=[c[0] for c in cursor.description]
            if len(columns)!=len(set(columns)):raise ValueError('Sorguda mükerrer sütun adı var; açık alias kullanın.')
            batches=[]
            while True:
                rows=cursor.fetchmany(self.arraysize)
                if not rows:break
                batches.append(pd.DataFrame.from_records(rows,columns=columns,coerce_float=False))
            return pd.concat(batches,ignore_index=True) if batches else pd.DataFrame(columns=columns)
        finally:
            cursor.close()
