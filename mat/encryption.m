clc; clear; close all;

%% ================= READ IMAGE =================
img = im2uint8(imread('lena.png'));
[M,N,~] = size(img);
R = img(:,:,1); G = img(:,:,2); B = img(:,:,3);
total = M*N;

%% ================= TENT MAP =================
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

%% ================= BIT PERMUTATION =================
R = bit_perm(R,perm_seq);
G = bit_perm(G,perm_seq);
B = bit_perm(B,perm_seq);

%% ================= BIT ROTATION =================
R = bit_rot(R,tent_key);
G = bit_rot(G,tent_key);
B = bit_rot(B,tent_key);

%% ================= TENT XOR =================
R = bitxor(R,reshape(tent_key,M,N));
G = bitxor(G,reshape(tent_key,M,N));
B = bitxor(B,reshape(tent_key,M,N));

%% ================= LORENZ DIFFUSION =================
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

R = feedback_diff(R,L);
G = feedback_diff(G,L);
B = feedback_diff(B,L);

%% ================= LOGISTIC MASK =================
r=3.99; x=0.4567; logi=zeros(total,1);
for i=1:total
    x=r*x*(1-x);
    logi(i)=x;
end
logi=uint8(mod(floor(logi*1e6),256));
logi=reshape(logi,M,N);

%% ===== INTER-CHANNEL DEPENDENCY =====
HD1 = bitxor(R,G);
HD2 = bitxor(G,B);
HD3 = bitxor(B,R);

% Save HD keys
HD_combined = cat(3,HD1,HD2,HD3);
imwrite(uint8(HD_combined),'HD_keys.png');

%% ===== FINAL MASKING =====
R = bitxor(bitxor(R,HD1),logi);
G = bitxor(bitxor(G,HD2),logi);
B = bitxor(bitxor(B,HD3),logi);

cipher = cat(3,R,G,B);
imwrite(cipher,'encrypted.png');
imshow(cipher); title('Encrypted Image');
disp(entropy(cipher));
%% ================= FUNCTIONS =================
function out = bit_perm(ch,seq)
[M,N]=size(ch);
bits=de2bi(ch(:),8,'left-msb'); bits=bits(:);
[~,p]=sort(seq);
bits=bits(p);
bits=reshape(bits,[],8);
out=reshape(uint8(bi2de(bits,'left-msb')),M,N);
end

function out = bit_rot(ch,key)
[M,N]=size(ch); f=ch(:);
for i=1:length(f)
    s=mod(double(key(i)),8);
    f(i)=bitor(bitshift(f(i),s),bitshift(f(i),s-8));
end
out=reshape(f,M,N);
end

function out = feedback_diff(ch,L)
[M,N]=size(ch); f=ch(:); L=L(:);
c=zeros(size(f),'uint8');
c(1)=bitxor(f(1),L(1));
for i=2:length(f)
    c(i)=bitxor(bitxor(f(i),L(i)),c(i-1));
end
out=reshape(c,M,N);
end