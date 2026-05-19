test:
	cc -o test -lm test.c nn.c && test.exe

music:
	cc -o music_train -lm music_train.c nn.c && music_train.exe