from tools.expense_validation import build_receipt_expense, build_text_expenses


def receipt(**changes):
    original = {
        "mata_uang": "IDR", "merchant": "Toko Uji", "tanggal": "2026-11-08", "subtotal": 112000,
        "items": [{"nama_asli_struk": "MIE GRNG", "qty": 2, "harga_satuan": 56000, "subtotal": 112000}],
        "komponen": [{"label_asli": "Pajak 10%", "jenis": "pajak", "nominal": 11200,
                      "persen": 10, "dasar": 112000, "perlakuan": "tambah"}],
        "total": 123200, "rincian_lengkap": True,
    }
    original.update(changes)
    return original


def receipt_expense(**changes):
    return build_receipt_expense(receipt(**changes), {
        "items": [{"index": 0, "nama": "Mie Goreng", "kategori": "Makanan & Minuman"}],
        "komponen": [{"index": 0, "jenis": "pajak", "perlakuan": "tambah"}],
    })


def text_expense(name="Makan uji", amount=15000):
    return build_text_expenses({"transaksi": [{"nama": name, "harga": amount, "qty": 1, "total": amount}],
                                "tanggal": "hari ini"})[0]
