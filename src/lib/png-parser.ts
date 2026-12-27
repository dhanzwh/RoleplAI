export async function extractTavernCharacter(file: File): Promise<any> {
  const buffer = await file.arrayBuffer();
  const view = new DataView(buffer);
  
  // Check PNG signature
  if (view.getUint32(0) !== 0x89504e47 || view.getUint32(4) !== 0x0d0a1a0a) {
    throw new Error("Bukan file PNG yang valid");
  }

  let offset = 8;
  while (offset < view.byteLength) {
    const length = view.getUint32(offset);
    const type = String.fromCharCode(
      view.getUint8(offset + 4),
      view.getUint8(offset + 5),
      view.getUint8(offset + 6),
      view.getUint8(offset + 7)
    );
    
    if (type === 'tEXt') {
      const dataOffset = offset + 8;
      const dataBytes = new Uint8Array(buffer, dataOffset, length);
      
      let nullIndex = -1;
      for (let i = 0; i < length; i++) {
        if (dataBytes[i] === 0) {
          nullIndex = i;
          break;
        }
      }
      
      if (nullIndex !== -1) {
        const keywordBytes = dataBytes.slice(0, nullIndex);
        const textBytes = dataBytes.slice(nullIndex + 1);
        
        const decoder = new TextDecoder('utf-8');
        const keyword = decoder.decode(keywordBytes);
        
        if (keyword === 'chara') {
          const text = decoder.decode(textBytes);
          try {
            // Tavern character data is base64 encoded JSON
            const decodedText = atob(text);
            return JSON.parse(decodedText);
          } catch (e) {
            try {
              return JSON.parse(text);
            } catch (e2) {
              console.error("Gagal mem-parsing data chara", e);
            }
          }
        }
      }
    }
    
    offset += 8 + length + 4; // length + type + data + crc
  }
  
  throw new Error("Tidak ada data karakter Tavern di dalam PNG");
}
