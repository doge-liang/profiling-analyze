"""Shared operator identity, independent of rank-local stream and task IDs."""
import hashlib
import json

FIELDS = {'input_shapes':'Input Shapes', 'input_dtypes':'Input Data Types',
          'input_formats':'Input Formats', 'output_shapes':'Output Shapes',
          'output_dtypes':'Output Data Types', 'output_formats':'Output Formats'}


def variant(record):
    raw = record.get('raw', {})
    fields = {key: str(raw.get(column) or '').strip() for key,column in FIELDS.items()}
    payload = json.dumps([record['name'],*[fields[key] for key in FIELDS]],ensure_ascii=True,separators=(',',':'))
    return dict(name=record['name'], variant_id='variant:'+hashlib.sha256(payload.encode()).hexdigest()[:24],
                **fields, missing_signature_fields=[key for key,value in fields.items() if not value])


def identity(row):
    # Legacy reports remain readable as explicitly name-only aggregates.
    return row.get('variant_id') or row['name']


def descriptor(row):
    return {key:row[key] for key in ('name','variant_id',*FIELDS,'missing_signature_fields') if key in row}


def aggregate(records):
    groups = {}
    for record in records:
        item = variant(record)
        row = groups.setdefault(item['variant_id'],dict(item,count=0,duration_ns=0,source_event_ids=[]))
        row['count'] += 1
        row['duration_ns'] += record['duration_ns']
        if record.get('source_event_id') is not None:
            row['source_event_ids'].append(record['source_event_id'])
    return sorted(groups.values(),key=lambda row:(-row['duration_ns'],identity(row)))
