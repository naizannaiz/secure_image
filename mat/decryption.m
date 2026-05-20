clc; clear; close all;

%% ================= READ CIPHER =================
cipher = im2uint8(imread('encrypted.png'));
[M,N,~] = size(cipher);
R = cipher(:,:,1); G = cipher(:,:,2); B = cipher(:,:,3);
total = M*N;

%% ================= REGENERATE KEYS =================
mu=1.99; x0=0.3456;
tent=zeros(total*8,1); tent(1)=x0;
for i=2:length(tent)
    if tent(i-1)<0.5
        tent(i)=mu*tent(i-1);
    else
        tent(i)=mu*(1-tent(i-1));
    end
end
tent_key = uint8(mod(floor(tent(1:total)*1e6),256));
perm_seq = tent(1:total*8);

sigma=10; beta=8/3; rho=28; dt=0.01;
x=1; y=1; z=1; L=zeros(total,1);
for i=1:total
    x=x+dt*sigma*(y-x);
    y=y+dt*(x*(rho-z)-y);
    z=z+dt*(x*y-beta*z);
    L(i)=x;
end
L=uint8(mod(floor(abs(L)*1e6),256));
L=reshape(L,M,N);

r=3.99; x=0.4567; logi=zeros(total,1);
for i=1:total
    x=r*x*(1-x);
    logi(i)=x;
end
logi=uint8(mod(floor(logi*1e6),256));
logi=reshape(logi,M,N);

%% ===== LOAD SAVED HD KEYS =====
HD_combined = imread('HD_keys.png');
HD1 = HD_combined(:,:,1);
HD2 = HD_combined(:,:,2);
HD3 = HD_combined(:,:,3);

%% ===== REVERSE FINAL MASK =====
R = bitxor(R,logi); R = bitxor(R,HD1);
G = bitxor(G,logi); G = bitxor(G,HD2);
B = bitxor(B,logi); B = bitxor(B,HD3);

%% ===== REVERSE LORENZ DIFFUSION =====
R = inv_feedback(R,L);
G = inv_feedback(G,L);
B = inv_feedback(B,L);

%% ===== REVERSE TENT XOR =====
R = bitxor(R,reshape(tent_key,M,N));
G = bitxor(G,reshape(tent_key,M,N));
B = bitxor(B,reshape(tent_key,M,N));

%% ===== REVERSE BIT ROTATION =====
R = inv_bit_rot(R,tent_key);
G = inv_bit_rot(G,tent_key);
B = inv_bit_rot(B,tent_key);

%% ===== REVERSE BIT PERMUTATION =====
R = inv_bit_perm(R,perm_seq);
G = inv_bit_perm(G,perm_seq);
B = inv_bit_perm(B,perm_seq);

plain = cat(3,R,G,B);
imshow(plain); title('Decrypted Image');

%% ================= FUNCTIONS =================
function out = inv_feedback(ch,L)
[M,N]=size(ch); f=ch(:); L=L(:);
p=zeros(size(f),'uint8');
p(1)=bitxor(f(1),L(1));
for i=2:length(f)
    p(i)=bitxor(bitxor(f(i),L(i)),f(i-1));
end
out=reshape(p,M,N);
end

function out = inv_bit_rot(ch,key)
[M,N]=size(ch); f=ch(:);
for i=1:length(f)
    s=mod(double(key(i)),8);
    f(i)=bitor(bitshift(f(i),-s),bitshift(f(i),8-s));
end
out=reshape(f,M,N);
end

function out = inv_bit_perm(ch,seq)
[M,N]=size(ch);
bits=de2bi(ch(:),8,'left-msb'); bits=bits(:);
[~,p]=sort(seq);
invp(p)=1:length(p);
bits=bits(invp);
bits=reshape(bits,[],8);
out=reshape(uint8(bi2de(bits,'left-msb')),M,N);
end