#pragma once
extern "C" {
#include "gridk.h"
}
struct Isa {
  const char *name; const ktab *table; const jtab *jtable; const gtab *gtable; const jgtab *jgtable;
  const ktab32 *table32; const gtab32 *gtable32;
};
Isa current_isa();
