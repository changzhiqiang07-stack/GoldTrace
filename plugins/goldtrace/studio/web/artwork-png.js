// This PNG stores material codes in A, not opacity. A Canvas round-trip would
// premultiply RGB by e.g. 10/255 and permanently lose most of the color bits.
const signature = new Uint8Array([137,80,78,71,13,10,26,10]);
const crcTable = Uint32Array.from({length:256},(_,index) => {
  let value = index;
  for (let i=0; i<8; i++) value = (value >>> 1) ^ (value & 1 ? 0xedb88320 : 0);
  return value;
});

function checksum(bytes) {
  let crc = 0xffffffff;
  for (const byte of bytes) crc = (crc >>> 8) ^ crcTable[(crc ^ byte) & 255];
  return (~crc) >>> 0;
}

function chunk(type,data) {
  const bytes = new Uint8Array(data.length+12);
  const fields = new DataView(bytes.buffer);
  fields.setUint32(0,data.length);
  bytes.set(new TextEncoder().encode(type),4);
  bytes.set(data,8);
  fields.setUint32(bytes.length-4,checksum(bytes.subarray(4,-4)));
  return bytes;
}

function paeth(a,b,c) {
  const p = a+b-c;
  const da = Math.abs(p-a), db = Math.abs(p-b), dc = Math.abs(p-c);
  if (da <= db && da <= dc) return a;
  return db <= dc ? b : c;
}

export async function readArtwork(blob) {
  const bad = new Error('当前图案层格式无效，请重启工作室后再试。');
  const data = new Uint8Array(await blob.arrayBuffer());
  if (!signature.every((byte,i) => data[i] === byte)) throw bad;
  const fields = new DataView(data.buffer);
  let width, height, end = false;
  const parts = [];
  for (let offset=8; offset+12<=data.length;) {
    const length = fields.getUint32(offset);
    const next = offset+12+length;
    if (next > data.length || checksum(data.subarray(offset+4,next-4)) !== fields.getUint32(next-4)) throw bad;
    const name = String.fromCharCode(...data.subarray(offset+4,offset+8));
    const bytes = data.subarray(offset+8,next-4);
    if (name === 'IHDR') {
      width = fields.getUint32(offset+8);
      height = fields.getUint32(offset+12);
      if (!width || !height || Math.max(width,height)>2048 || length!==13 ||
          bytes[8]!==8 || bytes[9]!==6 || bytes[10] || bytes[11] || bytes[12]) throw bad;
    } else if (name === 'IDAT') parts.push(bytes);
    else if (name === 'IEND') { end = true; break; }
    offset = next;
  }
  if (!end || !width || !parts.length) throw bad;
  const stride = width*4;
  const rows = new Uint8Array((stride+1)*height);
  const reader = new Blob(parts).stream().pipeThrough(new DecompressionStream('deflate')).getReader();
  let length = 0;
  for (;;) {
    const {value,done} = await reader.read();
    if (done) break;
    if (length+value.length > rows.length) { await reader.cancel(); throw bad; }
    rows.set(value,length);
    length += value.length;
  }
  if (length !== rows.length) throw bad;
  const pixels = new Uint8Array(stride*height);
  for (let y=0; y<height; y++) {
    const row = y*(stride+1);
    const filter = rows[row];
    if (filter>4) throw bad;
    for (let x=0; x<stride; x++) {
      const i = y*stride+x;
      const a = x>=4 ? pixels[i-4] : 0;
      const b = y ? pixels[i-stride] : 0;
      const c = y && x>=4 ? pixels[i-stride-4] : 0;
      let predictor = 0;
      if (filter===1) predictor = a;
      if (filter===2) predictor = b;
      if (filter===3) predictor = (a+b) >>> 1;
      if (filter===4) predictor = paeth(a,b,c);
      pixels[i] = rows[row+1+x]+predictor;
    }
  }
  return {width,height,pixels};
}

export async function writeArtwork(width,height,pixels) {
  const header = new Uint8Array(13);
  const view = new DataView(header.buffer);
  view.setUint32(0,width);
  view.setUint32(4,height);
  header[8] = 8;
  header[9] = 6;
  const stride = width*4;
  const rows = new Uint8Array((stride+1)*height);
  for (let y=0; y<height; y++) {
    rows.set(pixels.subarray(y*stride,(y+1)*stride),y*(stride+1)+1);
  }
  const stream = new Blob([rows]).stream().pipeThrough(new CompressionStream('deflate'));
  const compressed = new Uint8Array(await new Response(stream).arrayBuffer());
  return new File([signature,chunk('IHDR',header),chunk('IDAT',compressed),chunk('IEND',new Uint8Array())],
    'artwork.png',{type:'image/png'});
}
