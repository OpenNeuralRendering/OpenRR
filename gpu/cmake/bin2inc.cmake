# cmake -DIN=<file> -DOUT=<file.inc> -P bin2inc.cmake: the bytes of IN as a comma list for a C array
file(READ ${IN} hex HEX)
string(REGEX REPLACE "(..)" "0x\\1," bytes "${hex}")
file(WRITE ${OUT} "${bytes}\n")
