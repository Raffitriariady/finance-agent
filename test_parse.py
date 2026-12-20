"""Optional, live smoke check for the legacy Ollama parser."""


def main():
    from tools.parse_text import format_konfirmasi, proses_teks_pengeluaran

    teks = "beli bakso 15rb dan ojek 8rb"
    print("Input:", teks)
    hasil = proses_teks_pengeluaran(teks)
    if hasil.get("error"):
        print("ERROR:", hasil["error"])
        return 1
    print(format_konfirmasi(hasil))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
