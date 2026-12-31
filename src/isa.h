#pragma once
extern "C" {
#include "gridk.h"
}
struct Isa { const char *name; const ktab *table; const jtab *jtable; };
Isa current_isa();
