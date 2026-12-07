class Solution {
public:
    int compress(vector<char>& chars) {
        int n = chars.size();
        int write = 0;  // posisi tempat menulis hasil
        int read = 0;   // posisi pemindaian array asli

        while (read < n) {
            char ch = chars[read];
            int count = 0;

            // hitung panjang grup yang berurutan
            while (read < n && chars[read] == ch) {
                read++;
                count++;
            }

            // tulis karakternya
            chars[write++] = ch;

            // tulis jumlahnya hanya jika lebih dari 1
            if (count > 1) {
                for (char d : to_string(count)) {
                    chars[write++] = d;  // tiap digit ditulis sebagai karakter
                }
            }
        }
        return write;  // panjang baru array
    }
};