using namespace sci;
struct PrivateAux {
    int party; sci::OTPack* otpack;
    std::unique_ptr<MillionaireWithEquality> mill_and_eq;
    PrivateAux(int p,sci::IOPack* io,sci::OTPack* ot):party(p),otpack(ot),mill_and_eq(new MillionaireWithEquality(p,io,ot)){}
    void AND(uint8_t *x, uint8_t *y, uint8_t *z, int32_t size) {
  int32_t old_size = size;
  size = ((old_size + 1)/2) * 2;
  uint8_t* a = new uint8_t[size];
  uint8_t* b = new uint8_t[size];
  uint8_t* c = new uint8_t[size];
  a[size-1] = 0; b[size-1] = 0; // if size is odd, last element should be set
  memcpy(a, x, sizeof(uint8_t)*old_size);
  memcpy(b, y, sizeof(uint8_t)*old_size);
  switch (party) {
  case sci::ALICE: {
    PRG128 prg;
    prg.random_bool((bool *)c, size);
    uint8_t **ot_messages; // (size/2) X 16
    ot_messages = new uint8_t *[size / 2];
    for (int i = 0; i < size; i += 2)
      ot_messages[i / 2] = new uint8_t[16];
    for (int j = 0; j < 16; j++) {
      uint8_t bits_j[4]; // a01 || b01 || a11 || b11 (LSB->MSB)
      sci::uint8_to_bool(bits_j, j, 4);
      for (int i = 0; i < size; i += 2) {
        ot_messages[i / 2][j] =
            ((((a[i + 1] ^ bits_j[2]) & (b[i + 1] ^ bits_j[3])) ^ c[i + 1])
             << 1) |
            (((a[i] ^ bits_j[0]) & (b[i] ^ bits_j[1])) ^ c[i]);
      }
    }
    // otpack->kkot_16->send(ot_messages, size/2, 2);
    otpack->kkot[3]->send(ot_messages, size / 2, 2);
    for (int i = 0; i < size; i += 2)
      delete[] ot_messages[i / 2];
    delete[] ot_messages;
    break;
  }
  case sci::BOB: {
    uint8_t *ot_selection = new uint8_t[(size_t)size / 2];
    uint8_t *ot_result = new uint8_t[(size_t)size / 2];
    for (int i = 0; i < size; i += 2) {
      ot_selection[i / 2] =
          (b[i + 1] << 3) | (a[i + 1] << 2) | (b[i] << 1) | a[i];
    }
    // otpack->kkot_16->recv(ot_result, ot_selection, size/2, 2);
    otpack->kkot[3]->recv(ot_result, ot_selection, size / 2, 2);
    for (int i = 0; i < size; i += 2) {
      c[i] = ot_result[i / 2] & 1;
      c[i + 1] = ot_result[i / 2] >> 1;
    }
    delete[] ot_selection;
    delete[] ot_result;
    break;
  }
  }
  memcpy(z, c, sizeof(uint8_t)*old_size);
  delete[] a;
  delete[] b;
  delete[] c;
  return;
}
};
struct PrivateMath {std::unique_ptr<PrivateAux> aux;
    PrivateMath(int p,sci::IOPack* io,sci::OTPack* ot):aux(new PrivateAux(p,io,ot)){} };
