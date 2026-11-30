import Foundation
import zlib

/// Minimal ZIP writer (STORE method — the payloads are JPEG/PNG, already compressed).
/// Writes every file under `dir`, paths relative, so the server's zipfile +
/// manifest.jsonl layout lands exactly at <job>/arkit/.
enum ZipWriter {
  static func create(dir: URL, dest: URL) -> Bool {
    var entries: [(name: String, data: Data, crc: UInt32, mtime: Date)] = []
    let fm = FileManager.default
    guard let en = fm.enumerator(at: dir, includingPropertiesForKeys: [.isRegularFileKey]) else { return false }
    for case let url as URL in en {
      let vals = try? url.resourceValues(forKeys: [.isRegularFileKey])
      guard vals?.isRegularFile == true else { continue }
      guard let data = try? Data(contentsOf: url) else { continue }
      let name = url.path.replacingOccurrences(of: dir.path + "/", with: "")
      let mtime = (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
        ?? Date()
      let crc = data.withUnsafeBytes { crc32(0, $0.bindMemory(to: UInt8.self).baseAddress, uInt(data.count)) }
      entries.append((name, data, crc, mtime))
    }
    guard !entries.isEmpty else { return false }

    var out = Data()
    var central = Data()
    var offset = UInt32(0)
    for e in entries {
      let (dosTime, dosDate) = dos(e.mtime)
      let nameData = Data(e.name.utf8)
      var local = Data()
      local.u32(0x04034b50); local.u16(20); local.u16(0x0800)          // local sig, version, UTF-8 flag
      local.u16(0); local.u16(dosTime); local.u16(dosDate)              // method STORE, mtime
      local.u32(e.crc); local.u32(UInt32(e.data.count)); local.u32(UInt32(e.data.count))
      local.u16(UInt16(nameData.count)); local.u16(0)                   // name len, extra len
      out.append(local); out.append(nameData); out.append(e.data)

      var rec = Data()
      rec.u32(0x02014b50); rec.u16(20); rec.u16(20); rec.u16(0x0800)    // central sig, made/need, flags
      rec.u16(0); rec.u16(dosTime); rec.u16(dosDate)
      rec.u32(e.crc); rec.u32(UInt32(e.data.count)); rec.u32(UInt32(e.data.count))
      rec.u16(UInt16(nameData.count)); rec.u16(0); rec.u16(0)           // name, extra, comment
      rec.u16(0); rec.u16(0); rec.u32(0); rec.u32(offset)               // disk, attrs, offset
      central.append(rec); central.append(nameData)
      offset += UInt32(local.count + nameData.count + e.data.count)
    }
    let cdOffset = offset
    out.append(central)
    var eocd = Data()
    eocd.u32(0x06054b50); eocd.u16(0); eocd.u16(0)
    eocd.u16(UInt16(entries.count)); eocd.u16(UInt16(entries.count))
    eocd.u32(UInt32(central.count)); eocd.u32(cdOffset); eocd.u16(0)
    out.append(eocd)
    return (try? out.write(to: dest, options: .atomic)) != nil
  }

  private static func dos(_ date: Date) -> (UInt16, UInt16) {
    let c = Calendar(identifier: .gregorian)
    let p = c.dateComponents([.year, .month, .day, .hour, .minute, .second], from: date)
    let y = max(0, min(127, (p.year ?? 1980) - 1980))
    let time = UInt16((p.hour ?? 0) * 2048 + (p.minute ?? 0) * 32 + (p.second ?? 0) / 2)
    let dt = UInt16((y * 512) + (p.month ?? 1) * 32 + (p.day ?? 1))
    return (time, dt)
  }
}

private extension Data {
  mutating func u16(_ v: UInt16) {
    var x = v.littleEndian; append(Data(bytes: &x, count: 2))
  }
  mutating func u32(_ v: UInt32) {
    var x = v.littleEndian; append(Data(bytes: &x, count: 4))
  }
}
