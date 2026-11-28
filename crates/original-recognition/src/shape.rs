//! Shape-only adapter for the SHA-256-pinned YuNet export. ONNX's existing
//! reshape initializers already infer the cell count; keep every graph node,
//! initializer and operator attribute verbatim.

use super::Error;

const INVALID: Error = Error::ModelShape("unexpected pinned YuNet protobuf layout");

pub(super) fn dynamic_yunet(data: &[u8]) -> Result<Vec<u8>, Error> {
    let mut output = Vec::with_capacity(data.len());
    let mut fields = data;
    let mut found_graph = false;
    while !fields.is_empty() {
        let (tag, payload, raw) = field(&mut fields)?;
        if tag == 58 && !found_graph {
            found_graph = true;
            message(7, &rewrite_graph(payload)?, &mut output);
        } else if tag == 58 {
            return Err(INVALID);
        } else {
            output.extend_from_slice(raw);
        }
    }
    if !found_graph {
        return Err(INVALID);
    }
    Ok(output)
}

fn rewrite_graph(mut fields: &[u8]) -> Result<Vec<u8>, Error> {
    let mut output = Vec::with_capacity(fields.len());
    let (mut inputs, mut outputs, mut annotations) = (0, 0, 0);
    while !fields.is_empty() {
        let (tag, payload, raw) = field(&mut fields)?;
        match tag {
            90 => {
                message(
                    11,
                    &value_info(payload, &[1, 3, 640, 640], &[2, 3])?,
                    &mut output,
                );
                inputs += 1;
            }
            98 => {
                // Pinned graph order: cls, obj, bbox, kps; stride 8, 16, 32.
                let features = *[1, 1, 4, 10].get(outputs / 3).ok_or(INVALID)?;
                let cells = [6400, 1600, 400][outputs % 3];
                message(
                    12,
                    &value_info(payload, &[1, cells, features], &[1])?,
                    &mut output,
                );
                outputs += 1;
            }
            106 => annotations += 1, // Stale intermediate 640×640 ValueInfo shape hints.
            _ => output.extend_from_slice(raw),
        }
    }
    if (inputs, outputs, annotations) != (1, 12, 94) {
        return Err(INVALID);
    }
    Ok(output)
}

fn value_info(mut fields: &[u8], original: &[u64], dynamic: &[usize]) -> Result<Vec<u8>, Error> {
    let (tag, name, _) = field(&mut fields)?;
    if tag != 10 {
        return Err(INVALID);
    }
    let encode = |replace: bool| {
        let mut shape = Vec::new();
        for (i, &dim) in original.iter().enumerate() {
            if replace && dynamic.contains(&i) {
                message(1, &[], &mut shape); // Unknown dimension, not tied across heads.
            } else {
                let mut dimension = vec![8];
                write_varint(dim, &mut dimension);
                message(1, &dimension, &mut shape);
            }
        }
        let mut tensor = vec![8, 1]; // TensorProto.FLOAT
        message(2, &shape, &mut tensor);
        let mut ty = Vec::new();
        message(1, &tensor, &mut ty);
        let mut value = Vec::new();
        message(2, &ty, &mut value);
        value
    };
    if fields != encode(false) {
        return Err(INVALID);
    }
    let mut output = Vec::new();
    message(1, name, &mut output);
    output.extend(encode(true));
    Ok(output)
}

fn field<'a>(data: &mut &'a [u8]) -> Result<(u64, &'a [u8], &'a [u8]), Error> {
    let raw = *data;
    let tag = read_varint(data)?;
    let payload = match tag & 7 {
        0 => {
            read_varint(data)?;
            &[][..]
        }
        1 => take(data, 8)?,
        2 => {
            let size = usize::try_from(read_varint(data)?).map_err(|_| INVALID)?;
            take(data, size)?
        }
        5 => take(data, 4)?,
        _ => return Err(INVALID),
    };
    Ok((tag, payload, &raw[..raw.len() - data.len()]))
}

fn take<'a>(data: &mut &'a [u8], size: usize) -> Result<&'a [u8], Error> {
    let (head, tail) = data.split_at_checked(size).ok_or(INVALID)?;
    *data = tail;
    Ok(head)
}

fn read_varint(data: &mut &[u8]) -> Result<u64, Error> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let byte = take(data, 1)?[0];
        if shift == 63 && byte > 1 {
            return Err(INVALID);
        }
        value |= u64::from(byte & 127) << shift;
        if byte < 128 {
            return Ok(value);
        }
    }
    Err(INVALID)
}

fn write_varint(mut value: u64, data: &mut Vec<u8>) {
    while value >= 128 {
        data.push(value as u8 | 128);
        value >>= 7;
    }
    data.push(value as u8);
}

fn message(field: u64, value: &[u8], data: &mut Vec<u8>) {
    write_varint(field * 8 + 2, data);
    write_varint(value.len() as u64, data);
    data.extend_from_slice(value);
}
