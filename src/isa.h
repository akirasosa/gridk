#pragma once
extern "C" {
#include "gridk.h"
}
struct Isa { const char *name; const ktab *table; const jtab *jtable; const gtab *gtable; const jgtab *jgtable; };
Isa current_isa();
